"""E023: what is the mark in the inherited state? (experiments/E023-state-direction/README.md)

Prompt layout as E021 (g21.py): [chat prefix][image block P][image block Q][question]. The DeltaNet states (matrices and
convolution buffer of every DeltaNet layer) are edited at Q's block start, the attention cache never. S0 is the state
after the chat prefix. D_x is the mean, over 64 fixed donor blocks of kind x, of (state after chat prefix + block) - S0.
Conditions:
  usual       the state P left
  rw          S0
  sw_image    S0 + one other item's image block (as E021)
  mean_nb     S0 + D_nb      (donors: NaturalBench development photos)
  mean_tw     S0 + D_tw      (donors: rendered development scenes)
  mean_text   S0 + D_text    (donors: passages made of NaturalBench development questions)
  half_nb     S0 + 0.5 D_nb
  double_nb   S0 + 2 D_nb
  rand_nb     S0 + Gaussian noise with, per layer and head, the norm of D_nb (a sensitivity check, not a neutral baseline)
Quadruples and score keys as E021 ("first" asks about P, "last" about Q). Donors are disjoint from every scored item.
Identities (first --route-n items): I23_noop (own state written back) and I23_zero (S0 + 0 * D equals rw) use the same
route, I23_plain (against one plain forward) a different one.
"""
import argparse
import collections
import copy
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import harness as hz  # noqa: E402
import scenes  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import C0, Probe, describe, encode  # noqa: E402
from g11 import img_state  # noqa: E402
from g20 import load_nb, png  # noqa: E402
from g21 import emb_pos, mix_part, state_of, token_ids  # noqa: E402

TWIN_TEST = list(range(5200, 5500))  # never used before (E022 takes 4900-5199)
N_DONORS = 64
NB_DONORS = list(range(32))  # NaturalBench development rows 0..31, both images
TEXT_ROWS = range(32, 60)  # NaturalBench development rows whose questions make the donor passages
TW_DONORS = scenes.DEV[:N_DONORS]  # first image of each scene
CONDS = ["usual", "rw", "sw_image", "mean_nb", "mean_tw", "mean_text", "half_nb", "double_nb", "rand_nb"]
WORDS = ("first", "last")
ASK = {"twins": 'Does the {o} image show "{c}"? Please answer yes or no.',
       "nb": "Answer about the {o} image only. {c} Please answer yes or no."}
PROBE_Q = 'Does the input show "x"? Please answer yes or no.'
NAMES = ("recurrent_states", "conv_states")


def gdn_keys(H, cache):
    """Every (layer, state name, state index) of the DeltaNet states in `cache`."""
    out = []
    for i, t in enumerate(H.layer_types):
        if t == "linear_attention":
            for name in NAMES:
                for k, v in getattr(cache.layers[i], name).items():
                    assert v is not None, (i, name, k)
                    out.append((i, name, k))
    return out


def get(cache, key):
    i, name, k = key
    return getattr(cache.layers[i], name)[k]


def with_states(cache, values):
    """Copy of `cache` (after the chat prefix) whose DeltaNet states are `values`."""
    out = copy.deepcopy(cache)
    for (i, name, k), v in values.items():
        getattr(out.layers[i], name)[k] = v.to(get(cache, (i, name, k)).dtype)
    return out


def prefix_state(H, R, feat, img):
    enc = encode(H, [img], PROBE_Q, False)
    emb, pos = H.embed(enc, [feat])
    return R.run(None, emb, pos, 0, C0)[0], enc["input_ids"][0][:C0].tolist()


def donor_vectors(H, R, P, root):
    """D_x for x in nb, tw, text: dict kind -> {key: float32 tensor}, plus S0 and the prefix ids."""
    rows = load_nb(root, "dev")
    nb = [png(rows[r][f"image_{j}"]) for r in NB_DONORS for j in (0, 1)]
    tw = [scenes.images(scenes.scene(s))[0] for s in TW_DONORS]
    assert len(nb) == len(tw) == N_DONORS
    S0, pre = prefix_state(H, R, H.features([nb[0]])[0], nb[0])
    keys = gdn_keys(H, S0)
    base = {key: get(S0, key).float() for key in keys}
    sums = {kind: {key: torch.zeros_like(base[key]) for key in keys} for kind in ("nb", "tw", "text")}
    cos = {kind: [] for kind in ("nb", "tw")}
    states = {"nb": (img_state(P, im, H.features([im])[0]) for im in nb),
              "tw": (img_state(P, im, H.features([im])[0]) for im in tw)}
    questions = [rows[r][f"question_{j}"] for r in TEXT_ROWS for j in (0, 1)]
    states["text"] = (state_of(R, *emb_pos(H, pre + token_ids(H, "<passage>\n" + " ".join(
        questions[(2 * d + t) % len(questions)] for t in range(8)) + "\n</passage>\n"))) for d in range(N_DONORS))
    flat = lambda d: torch.cat([d[key].flatten() for key in keys if key[1] == "recurrent_states"])
    singles = {kind: [] for kind in cos}
    for kind, gen in states.items():
        n = 0
        for st in gen:
            d = {key: get(st, key).float() - base[key] for key in keys}
            for key in keys:
                sums[kind][key] += d[key]
            if kind in singles:
                singles[kind].append(flat(d).cpu())
            n += 1
        assert n == N_DONORS, (kind, n)
    D = {kind: {key: v / N_DONORS for key, v in s.items()} for kind, s in sums.items()}
    for kind in cos:
        mean = flat(D[kind]).cpu()
        cos[kind] = [float(torch.nn.functional.cosine_similarity(v, mean, dim=0)) for v in singles[kind]]
    info = {"cos_single_vs_mean": cos,
            "cos_mean_nb_tw": float(torch.nn.functional.cosine_similarity(flat(D["nb"]), flat(D["tw"]), dim=0)),
            "cos_mean_nb_text": float(torch.nn.functional.cosine_similarity(flat(D["nb"]), flat(D["text"]), dim=0)),
            "norm": {kind: float(flat(D[kind]).norm()) for kind in D},
            "norm_prefix_state": float(torch.cat([base[key].flatten() for key in keys
                                                  if key[1] == "recurrent_states"]).norm())}
    return S0, base, D, pre, info


def noise_like(D, seed=23):
    """Gaussian noise with the norm of D, per layer and, for the recurrent matrices, per head."""
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for key in sorted(D, key=str):
        v = D[key]
        z = torch.randn(v.shape, generator=gen).to(v.device, v.dtype)
        if key[1] == "recurrent_states":
            assert v.ndim == 4, v.shape  # (batch, heads, key dim, value dim)
            z = z * (v.norm(dim=(2, 3), keepdim=True) / z.norm(dim=(2, 3), keepdim=True))
        else:
            z = z * (v.norm() / z.norm())
        out[key] = z
    return out


def vector_states(S0, base, D):
    Z = noise_like(D["nb"])
    add = lambda d, g: with_states(S0, {k: base[k] + g * d[k] for k in base})
    return {"mean_nb": add(D["nb"], 1.0), "mean_tw": add(D["tw"], 1.0), "mean_text": add(D["text"], 1.0),
            "half_nb": add(D["nb"], 0.5), "double_nb": add(D["nb"], 2.0), "rand_nb": add(Z, 1.0),
            "zero": add(D["nb"], 0.0)}


def items_of(kind, split, start, n, root):
    """[(id, getter of the two images, the two questions or captions)]."""
    if kind == "nb":
        rows = load_nb(root, split)[start:start + n]
        out = [(r["index"], lambda r=r: [png(r["image_0"]), png(r["image_1"])], [r["question_0"], r["question_1"]])
               for r in rows]
        if split == "dev":
            assert start >= TEXT_ROWS.stop > max(NB_DONORS), "development items must not overlap the donors"
    else:
        seeds = (scenes.DEV if split == "dev" else TWIN_TEST)[start:start + n]
        assert not set(seeds) & set(TW_DONORS), "items must not overlap the donors"
        out = []
        for s in seeds:
            sc = scenes.scene(s)
            out.append((s, lambda sc=sc: list(scenes.images(sc)), [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]))
    assert len(out) == n, (len(out), n)
    return out


def empty_quad():
    return [[np.nan, np.nan], [np.nan, np.nan]]


def one_item(H, R, P, vectors, S0, pre, ims, fs, other, ofeat, ask, qs, route):
    m = collections.defaultdict(empty_quad)
    ident = {}
    S_img = img_state(P, other, ofeat)
    for r in (0, 1):
        p, q = r, 1 - r
        encs = [encode(H, [ims[p], ims[q]], ask.format(o=w, c=qs[j]), False) for w in WORDS for j in (0, 1)]
        (ps, pe), (vs, ve) = H.image_spans(encs[0])
        lq, s_q, e_q = pe + 1, vs - 1, ve + 1
        assert ps - 1 == C0 and s_q == lq
        for e_ in encs:
            assert torch.equal(e_["input_ids"][0][:e_q], encs[0]["input_ids"][0][:e_q])
        assert encs[0]["input_ids"][0][:C0].tolist() == pre, "chat prefix differs from the donors'"
        E = [H.embed(e_, [fs[p], fs[q]]) for e_ in encs]
        emb, pos = E[0]
        A = R.run(None, emb, pos, 0, lq)[0]
        rw = mix_part(H, A, S0, "all")
        make = {"usual": lambda: A, "rw": lambda: rw, "sw_image": lambda: mix_part(H, A, S_img, "all")}
        for c in CONDS:
            start = make[c]() if c in make else mix_part(H, A, vectors[c], "all")
            sc = P.cont(start, E, s_q, e_q)
            for j in (0, 1):
                m[f"first|{c}"][p][j] = sc[j]
                m[f"last|{c}"][q][j] = sc[2 + j]
            if route and c == "usual":
                usual = sc
            if route and c == "rw":
                rewound = sc
        if route:
            v = P.cont(mix_part(H, A, A, "all"), E, s_q, e_q)
            ident["I23_noop"] = max(ident.get("I23_noop", 0.0), max(abs(a - b) for a, b in zip(v, usual)))
            v = P.cont(mix_part(H, A, vectors["zero"], "all"), E, s_q, e_q)
            ident["I23_zero"] = max(ident.get("I23_zero", 0.0), max(abs(a - b) for a, b in zip(v, rewound)))
            plain = H.score_feats(encs[0], [fs[p], fs[q]])
            ident["I23_plain"] = max(ident.get("I23_plain", 0.0), abs(plain - usual[0]))
    return m, ident


@torch.no_grad()
def run_job(H, R, job, vec, root, out_dir, route_n):
    kind, model, dtype, split, start, n = job
    print("JOB", job, flush=True)
    P = Probe(H, R)
    S0, pre, vectors, info = vec
    items = items_of(kind, split, start, n, root)
    S = collections.defaultdict(list)
    ident = collections.defaultdict(float)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    first = None
    nxt = None
    for i, (iid, getter, qs) in enumerate(items):
        ims = nxt if nxt is not None else getter()
        if first is None:
            first = ims
        if i + 1 < len(items):
            nxt = items[i + 1][1]()
            other = nxt[0]
        else:
            other = first[0]
        fs = [H.features([im])[0] for im in ims]
        m, idn = one_item(H, R, P, vectors, S0, pre, ims, fs, other, H.features([other])[0], ASK[kind], qs, i < route_n)
        for k, v in m.items():
            S[k].append(v)
        for k, v in idn.items():
            ident[k] = max(ident[k], float(v))
        if i == 0:
            print("identities", dict(ident), "peak GB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True)
        if i < 3 or i % 10 == 9:
            print(f"item {i + 1}/{n}  {time.time() - t0:.0f}s", flush=True)

    def sha(p):
        return hashlib.sha256(open(os.path.join(HERE, p), "rb").read()).hexdigest()
    res = {"kind": kind, "model": model, "dtype": dtype, "split": split, "start": start, "n": n,
           "ids": [int(it[0]) for it in items], "conds": CONDS, "ask": ASK[kind], "vectors": info, "env": hz.env_info(__file__),
           "sha256": {f: sha(f) for f in ("g23.py", "g21.py", "g20.py", "g11.py", "g10.py", "g5.py", "harness.py",
                                         "scenes.py")},
           "identity": dict(ident), "s_per_item": (time.time() - t0) / n,
           "finite": bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values())),
           "scores": {k: np.asarray(v, float).tolist() for k, v in S.items()},
           "describe": {k: describe(v) for k, v in S.items()}}
    name = f"g23_{kind}_{model.split('/')[-1]}_{split}.json"
    json.dump(res, open(os.path.join(out_dir, name), "w"), indent=1, default=hz.jsonable)
    print("saved", name, "identity", res["identity"], "finite", res["finite"], "s/item", round(res["s_per_item"], 1),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="kind:model:dtype:split:start:n, comma separated; kind twins|nb")
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--route-n", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [j.split(":") for j in a.jobs.split(",")]
    H = R = vec = None
    loaded = None
    for kind, model, dtype, split, start, n in jobs:  # list jobs of one model together: it is loaded once
        if loaded != (model, dtype):
            H = R = vec = None
            gc.collect()
            torch.cuda.empty_cache()
            H = hz.Harness(model, dtype, "cuda")
            R = Runner(H)
            loaded = (model, dtype)
            with torch.no_grad():
                S0, base, D, pre, info = donor_vectors(H, R, Probe(H, R), a.data)
                vec = (S0, pre, vector_states(S0, base, D), info)
            print("vectors", {k: v for k, v in info.items() if k != "cos_single_vs_mean"},
                  {k: [round(float(np.mean(v)), 3), round(float(np.min(v)), 3)] for k, v in info["cos_single_vs_mean"].items()},
                  flush=True)
        run_job(H, R, (kind, model, dtype, split, int(start), int(n)), vec, a.data, a.out, a.route_n)
    print("done", a.out, flush=True)  # gate and rules are computed locally by scripts/e023_rules.py


if __name__ == "__main__":
    main()
