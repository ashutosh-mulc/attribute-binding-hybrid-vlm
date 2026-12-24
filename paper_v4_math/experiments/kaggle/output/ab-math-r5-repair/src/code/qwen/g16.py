"""E016: the DeltaNet-state interventions on NaturalBench yes/no items (real photos; experiments/E016-naturalbench).

Each item: two photos I0, I1 and two questions Q0 (Yes on I0, No on I1) and Q1 (No on I0, Yes on I1). Quadruple rows =
the asked-about image x, columns = Q0, Q1; correct on the diagonal, as for the twin scenes. The two photos are different
scenes (paired so that the same question gets opposite answers), not look-alike twins.
Prompts (the question as distributed, then):
  alone, pair, harm  "Answer about the last image only. {q} Please answer yes or no."
  recall             "Answer about the first image only. {q} Please answer yes or no."
Arms as g13.py: alone; recall (P = I_x, Q = the other photo): usual, rw, sw_other; pair (P = the other photo, Q = I_x):
usual, usual_R6, rw, rw_R6, sw_other, sw_other_R6; harm (P = I0 of the next item, Q = I_x): usual, rw.
Machinery: g12.variants, g11.img_state/identities, g10.Probe/encode (unchanged).
"""
import argparse
import collections
import glob
import io
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import harness as hz  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import Probe, describe, encode  # noqa: E402
from g11 import identities, img_state  # noqa: E402
from g12 import nomask_identity, variants  # noqa: E402

LAST = "Answer about the last image only. {q} Please answer yes or no."
FIRST = "Answer about the first image only. {q} Please answer yes or no."
RECALL = ["usual", "rw", "sw_other"]
PAIR = ["usual", "usual_R6", "rw", "rw_R6", "sw_other", "sw_other_R6"]
HARM = ["usual", "rw"]


def load(root, split):
    files = sorted(glob.glob(os.path.join(root, "**", f"{split}.parquet"), recursive=True))
    assert len(files) == 1, files
    return pq.read_table(files[0]).to_pylist()


def image(b):
    return Image.open(io.BytesIO(b)).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--route-n", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    P = Probe(H, R)
    items = load(a.data, a.split)[:a.n]
    assert len(items) == a.n
    S = collections.defaultdict(list)
    ident = collections.defaultdict(float)
    t0 = time.time()
    for k, it in enumerate(items):
        ims = [image(it["image_0"]), image(it["image_1"])]
        qs = [it["question_0"], it["question_1"]]
        other = image(items[(k + 1) % len(items)]["image_0"])
        tf = [H.features([im])[0] for im in ims]
        fo = H.features([other])[0]
        N = {"other": img_state(P, other, fo)}
        if k < a.route_n:
            found = identities(P, H, R, ims, tf, qs[0])
            found["I12_nomask"] = nomask_identity(P, ims, tf, qs[0])
            for key, v in found.items():
                ident[key] = max(ident[key], v)
            print("identities", {k_: round(v_, 8) for k_, v_ in ident.items()}, flush=True)
        m = collections.defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])

        def put(key, x, sc):
            m[key][x][x], m[key][x][1 - x] = sc[0], sc[1]
        for x in (0, 1):
            ordered = (qs[x], qs[1 - x])
            tl = [LAST.format(q=q) for q in ordered]
            tr = [FIRST.format(q=q) for q in ordered]
            put("alone", x, P.single([encode(H, [ims[x]], t, False) for t in tl], [tf[x]]))
            for arm, texts, first, second, names in (
                    ("recall", tr, (ims[x], tf[x]), (ims[1 - x], tf[1 - x]), RECALL),
                    ("pair", tl, (ims[1 - x], tf[1 - x]), (ims[x], tf[x]), PAIR),
                    ("harm", tl, (other, fo), (ims[x], tf[x]), HARM)):
                encs = [encode(H, [first[0], second[0]], t, False) for t in texts]
                for var, sc in variants(P, encs, [first[1], second[1]], N, names).items():
                    put(f"{arm}|{var}", x, sc)
        for key, v in m.items():
            S[key].append(v)
        if k < 3 or k % 10 == 9:
            print(f"item {k + 1}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    res = {"model": a.model, "dtype": a.dtype, "device": a.device, "split": a.split,
           "ids": [it["index"] for it in items], "sources": [it["source"] for it in items],
           "env": hz.env_info(__file__), "identity": dict(ident), "s_per_item": (time.time() - t0) / len(items),
           "finite": bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values())),
           "scores": {k: np.asarray(v, float).tolist() for k, v in S.items()},
           "describe": {k: describe(v) for k, v in S.items()}}
    json.dump(res, open(os.path.join(a.out, "g16_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("identity", res["identity"], "finite", res["finite"], "s/item", round(res["s_per_item"], 1))
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
