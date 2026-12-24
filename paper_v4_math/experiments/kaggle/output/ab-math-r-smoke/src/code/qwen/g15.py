"""E015: does the inherited DeltaNet state decide which image is "first"? (experiments/E015-order-swap/README.md)

Machinery as E010 (code/qwen/g10.py Probe, imported; no earlier script is changed). Two images, P first and Q second.
S0 = DeltaNet recurrent + conv states after the 3-token chat prefix (has read no image); SO = the same after the chat
prefix and the block of an unrelated image O (image A of the next scene, as in g7.py), in the same format. Only
DeltaNet states are replaced; the attention cache, positions and token order never change.

Variants (state P's block starts from / state Q's block starts from):
  usual  S0 / the state after P          (P unmarked, Q marked: the normal input)
  rw     S0 / S0                          (both unmarked: the E007 rewind)
  markP  SO / the state after P-from-SO   (both marked)
  swap   SO / S0                          (P marked, Q unmarked: the marks in reverse order)
In format L ("Picture N: " labels, g10.py) a block includes its label. Pair-arm variants also run with the question
hidden from P's block (suffix _R6).

Arms: recall (question about the FIRST image, Q = P's colour-swapped twin) and pair (question about the LAST image,
P = the target's twin). Quadruple rows = the asked-about image in {A, B}, columns = captions A, B.
Identities (first --route-n scenes): those of g10.py, and I15_c0split (this script's usual path, split at the end of
the chat prefix, vs one chunk), limit 1e-4.
"""
import argparse
import collections
import copy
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
from g10 import C0, LIM, WORD, Probe, encode, identities  # noqa: E402

LIM15 = dict(LIM, I15_c0split=1e-4)
VARS = ("usual", "rw", "markP", "swap")


def state_after_block(P, img, feat, label):
    """Cache after the chat prefix and one image block (label included in format L)."""
    H, R = P.H, P.R
    enc = encode(H, [img], WORD["recall"]["W1"].format(c="x"), label)
    (ps, pe), = H.image_spans(enc)
    emb, pos = H.embed(enc, [feat])
    return R.run(None, emb, pos, 0, pe + 1)[0]


def variants(P, encs, feats, label, cO, r6=False):
    H, R = P.H, P.R
    g = P.layout(encs[0])
    lq, s_q, e_q = g["lq"], g["s_q"], g["e_q"]
    for e_ in encs:
        assert torch.equal(e_["input_ids"][0][:e_q], encs[0]["input_ids"][0][:e_q])
    E = [H.embed(e_, feats) for e_ in encs]
    emb, pos = E[0]
    S0 = R.run(None, emb, pos, 0, C0)[0]
    A0 = R.run(copy.deepcopy(S0), emb, pos, C0, lq)[0]  # P's block from S0
    AO = R.run(H.mix_cache(S0, cO, "gdn"), emb, pos, C0, lq)[0]  # P's block from SO

    def after(A):  # Q's label (if any) read with the state after P
        return R.run(copy.deepcopy(A), emb, pos, lq, s_q)[0] if label else A

    def clean(A):  # Q's block (label included) from S0
        B = H.mix_cache(A, S0, "gdn")
        return R.run(B, emb, pos, lq, s_q)[0] if label else B
    caches = {"usual": after(A0), "rw": clean(A0), "markP": after(AO), "swap": clean(AO)}
    out = {k: P.cont(c, E, s_q, e_q) for k, c in caches.items()}
    if r6:
        out.update({f"{k}_R6": P.cont(c, E, s_q, e_q, cap_cols=(C0, lq)) for k, c in caches.items()})
    return out, (E, s_q, e_q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda", help="E015 dev ran with --device mps")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--start", type=int, default=100, help="index into the split's seeds (dev 2000-2149, test 3000-3899)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--route-n", type=int, default=1)
    ap.add_argument("--readme", default="experiments/E015-order-swap/README.md", help="pre-registration, hashed")
    ap.add_argument("--smoke", action="store_true", help="print identities and timing only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    P = Probe(H, R)
    ids = (scenes.DEV if a.split == "dev" else scenes.TEST)[a.start:a.start + a.n]
    assert len(ids) == a.n, (len(ids), a.n)
    root = os.path.join(HERE, "..", "..")

    def sha(p):
        p = os.path.join(root, p)
        return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    res = {"model": a.model, "dtype": a.dtype, "device": a.device, "split": a.split, "scene_ids": ids,
           "env": hz.env_info(__file__), "sha256": {"g15.py": sha("code/qwen/g15.py"), "g10.py": sha("code/qwen/g10.py"),
                                                    "README": sha(a.readme)}}
    S = collections.defaultdict(list)
    ident = {}
    t0 = time.time()
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
        reps = [scenes.replacement(sc, "objs"), scenes.replacement(sc, "swap")]
        tf = [H.features([im])[0] for im in ims]
        other = scenes.images(scenes.scene(ids[(k + 1) % len(ids)]))[0]
        fo = H.features([other])[0]
        cO = {fmt: state_after_block(P, other, fo, fmt == "L") for fmt in ("U", "L")}
        if k < a.route_n:
            for key, v in identities(P, H, R, ims, tf, caps).items():
                ident[key] = max(ident.get(key, 0.0), v)
            enc = encode(H, [ims[0], ims[1]], WORD["recall"]["W1"].format(c=caps[0]), False)
            out, (E, s_q, e_q) = variants(P, [enc], [tf[0], tf[1]], False, cO["U"])
            whole = R.run(None, *E[0], 0, s_q)[0]
            ident["I15_c0split"] = max(ident.get("I15_c0split", 0.0), abs(P.cont(whole, E, s_q, e_q)[0] - out["usual"][0]))
            print("identities", {k_: round(v_, 8) for k_, v_ in ident.items()}, flush=True)
        m = collections.defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])

        def put(key, x, sc2):
            m[key][x][x], m[key][x][1 - x] = sc2[0], sc2[1]
        for x in (0, 1):
            for fmt in ("U", "L"):
                label = fmt == "L"
                wds = ("W1",) if fmt == "U" else ("W1", "W2")
                tr = [WORD["recall"][w].format(c=t) for w in wds for t in (caps[x], caps[1 - x], reps[x])]
                tp = [WORD["pair"][w].format(c=t) for w in wds for t in (caps[x], caps[1 - x])]
                out, _ = variants(P, [encode(H, [ims[x], ims[1 - x]], t, label) for t in tr], [tf[x], tf[1 - x]],
                                  label, cO[fmt])
                for var, scs in out.items():
                    for i, w in enumerate(wds):
                        put(f"recall|{fmt}|twin|{var}|{w}", x, scs[3 * i:3 * i + 2])
                out, _ = variants(P, [encode(H, [ims[1 - x], ims[x]], t, label) for t in tp], [tf[1 - x], tf[x]],
                                  label, cO[fmt], r6=True)
                for var, scs in out.items():
                    for i, w in enumerate(wds):
                        put(f"pair|{fmt}|twin|{var}|{w}", x, scs[2 * i:2 * i + 2])
        for key, v in m.items():
            S[key].append(v)
        print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["timing_s"] = time.time() - t0
    res["identity"] = ident
    # float32 limits of E015; other dtypes are judged from the raw values by the rules script (D17, DECISIONS.md)
    res["identity_ok"] = (bool(all(v <= LIM15[k.rsplit("_", 1)[0] if k.rsplit("_", 1)[1] in ("U", "L") else k]
                                   for k, v in ident.items())) if a.dtype == "float32" else None)
    res["finite"] = bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values()))
    if a.smoke:
        print(json.dumps({"identity_ok": res["identity_ok"], "finite": res["finite"], "n_conditions": len(S),
                          "s_per_scene": res["timing_s"] / len(ids)}))
        return
    res["scores"] = {k: np.asarray(v, float).tolist() for k, v in S.items()}
    json.dump(res, open(os.path.join(a.out, "g15_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
