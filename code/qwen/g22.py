"""E022: do other wordings of "first" and "last" also depend on the inherited DeltaNet state?
(experiments/E022-phrasings/README.md)

Prompt layout and edit as E021 (g21.py): [chat prefix][image block P][image block Q][question]. The DeltaNet states are
edited at Q's block start, the attention cache never. Conditions: usual, rw (matrices and convolution buffer <- the state
after the chat prefix). Each phrasing has one question that names the earlier image (P) and one that names the later
image (Q). Quadruple rows = the image asked about, columns = the item's two captions or questions, correct on the
diagonal, both image orders. As in E021, "first" in a score key means the question about P and "last" the one about Q.
The last two phrasings write "Picture 1: " and "Picture 2: " before the images (the chat template's add_vision_id). The
edit is then at the start of Q's label, so that the label and the image block are both read from the edited state.
Identities (first --route-n items): I22_noop (own state written back; same route), I22_plain (against one plain forward;
different route).
"""
import argparse
import collections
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
from g20 import load_nb, png  # noqa: E402
from g21 import mix_part  # noqa: E402

TWIN_TEST = list(range(4900, 5200))  # never used before (E020 4000-4299, E021 4300-4599; 4600-4899 are left free)
CONDS = ["usual", "rw"]
END = " Please answer yes or no."


def pairs(a, b, template):
    return (template.format(o=a, c="{c}"), template.format(o=b, c="{c}"))


_TW = 'Does the {o} image show "{c}"?' + END
_NB = "Answer about the {o} image only. {c}" + END
PHRASINGS = {
    "twins": {
        "first_last": pairs("first", "last", _TW),  # the wording of every earlier test
        "first_second": pairs("first", "second", _TW),
        "earlier_later": pairs("earlier", "later", _TW),
        "numbers": pairs("1", "2", 'Does image {o} show "{c}"?' + END),
        "word_after": pairs("first", "last", 'Is "{c}" shown in the {o} image?' + END),
        "chinese": pairs("第一张", "最后一张", "{o}图片里是否显示了“{c}”？请用Yes或No回答。"),
        "picture_label": pairs("1", "2", 'Does Picture {o} show "{c}"?' + END),
        "first_last_labelled": pairs("first", "last", _TW),
    },
    "nb": {
        "first_last": pairs("first", "last", _NB),
        "first_second": pairs("first", "second", _NB),
        "earlier_later": pairs("earlier", "later", _NB),
        "numbers": pairs("1", "2", "Answer about image {o} only. {c}" + END),
        "word_after": pairs("first", "last", "{c} Answer about the {o} image only." + END),
        "chinese": pairs("第一张", "最后一张", "请只根据{o}图片回答。{c} 请用Yes或No回答。"),
        "picture_label": pairs("1", "2", "Answer about Picture {o} only. {c}" + END),
        "first_last_labelled": pairs("first", "last", _NB),
    },
}
LABELLED = ("picture_label", "first_last_labelled")  # asked with "Picture n: " written before each image


def items_of(kind, split, start, n, root):
    """[(id, getter of the two images, the two questions or captions)]."""
    if kind == "nb":
        rows = load_nb(root, split)[start:start + n]
        out = [(r["index"], lambda r=r: [png(r["image_0"]), png(r["image_1"])], [r["question_0"], r["question_1"]])
               for r in rows]
    else:
        seeds = (scenes.DEV if split == "dev" else TWIN_TEST)[start:start + n]
        out = []
        for s in seeds:
            sc = scenes.scene(s)
            out.append((s, lambda sc=sc: list(scenes.images(sc)), [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]))
    assert len(out) == n, (len(out), n)
    return out


def empty_quad():
    return [[np.nan, np.nan], [np.nan, np.nan]]


def one_item(H, R, P, ims, fs, phrasings, qs, route):
    m = collections.defaultdict(empty_quad)
    ident = {}
    groups = [(False, [n for n in phrasings if n not in LABELLED]), (True, [n for n in phrasings if n in LABELLED])]
    for r in (0, 1):
        p, q = r, 1 - r
        for label, names in groups:
            texts = [phrasings[n][slot].format(c=qs[j]) for n in names for slot in (0, 1) for j in (0, 1)]
            encs = [encode(H, [ims[p], ims[q]], t, label) for t in texts]
            (ps, pe), (vs, ve) = H.image_spans(encs[0])
            lq, s_q, e_q = pe + 1, vs - 1, ve + 1  # lq: end of P's block, where Q's label (if any) starts
            assert ps - 1 == C0 + (5 if label else 0) and s_q - lq == (5 if label else 0)
            for e_ in encs:
                assert torch.equal(e_["input_ids"][0][:e_q], encs[0]["input_ids"][0][:e_q])
            E = [H.embed(e_, [fs[p], fs[q]]) for e_ in encs]
            emb, pos = E[0]
            S0 = R.run(None, emb, pos, 0, C0)[0]
            A = R.run(None, emb, pos, 0, lq)[0]
            for c in CONDS:
                sc = P.cont(A if c == "usual" else mix_part(H, A, S0, "all"), E, lq, e_q)
                k = 0
                for n in names:
                    for slot, word, row in ((0, "first", p), (1, "last", q)):
                        for j in (0, 1):
                            m[f"{n}|{word}|{c}"][row][j] = sc[k]
                            k += 1
                if route and c == "usual":
                    usual = sc
            if route:
                v = P.cont(mix_part(H, A, A, "all"), E[:4], lq, e_q)
                ident["I22_noop"] = max(ident.get("I22_noop", 0.0), max(abs(a - b) for a, b in zip(v, usual[:4])))
                plain = H.score_feats(encs[0], [fs[p], fs[q]])
                ident["I22_plain"] = max(ident.get("I22_plain", 0.0), abs(plain - usual[0]))
    return m, ident


@torch.no_grad()
def run_job(H, R, job, root, out_dir, route_n):
    kind, model, dtype, split, start, n = job
    print("JOB", job, flush=True)
    P = Probe(H, R)
    phrasings = PHRASINGS[kind]
    items = items_of(kind, split, start, n, root)
    S = collections.defaultdict(list)
    ident = collections.defaultdict(float)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for i, (iid, get, qs) in enumerate(items):
        ims = get()
        fs = [H.features([im])[0] for im in ims]
        m, idn = one_item(H, R, P, ims, fs, phrasings, qs, i < route_n)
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
           "ids": [int(it[0]) for it in items], "conds": CONDS, "phrasings": phrasings, "env": hz.env_info(__file__),
           "sha256": {f: sha(f) for f in ("g22.py", "g21.py", "g20.py", "g10.py", "g5.py", "harness.py", "scenes.py")},
           "identity": dict(ident), "s_per_item": (time.time() - t0) / n,
           "finite": bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values())),
           "scores": {k: np.asarray(v, float).tolist() for k, v in S.items()},
           "describe": {k: describe(v) for k, v in S.items()}}
    name = f"g22_{kind}_{model.split('/')[-1]}_{split}.json"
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
    H = R = None
    loaded = None
    for kind, model, dtype, split, start, n in jobs:  # list jobs of one model together: it is loaded once
        if loaded != (model, dtype):
            H = R = None
            gc.collect()
            torch.cuda.empty_cache()
            H = hz.Harness(model, dtype, "cuda")
            R = Runner(H)
            loaded = (model, dtype)
        run_job(H, R, (kind, model, dtype, split, int(start), int(n)), a.data, a.out, a.route_n)
    print("done", a.out, flush=True)  # gate and rules are computed locally by scripts/e022_rules.py


if __name__ == "__main__":
    main()
