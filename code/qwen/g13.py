"""E013: the DeltaNet-state interventions on ColorSwap (experiments/E013-colorswap/README.md). Machinery of g12.py
(variants), g11.py (img_state, identities) and g10.py (Probe, encode). Images resized to SIZE x SIZE.

Per item, x in {0, 1} picks image_{x+1}; quadruple rows = the asked-about image, columns = caption_1, caption_2.
  alone  the single image.
  recall P = image x, Q = the other image of the item; question about P.
  pair   P = the other image, Q = image x; question about Q.
  harm   P = image_1 of the next item, Q = image x; question about Q.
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
from g10 import WORD, Probe, describe, encode  # noqa: E402
from g11 import identities, img_state  # noqa: E402
from g12 import nomask_identity, variants  # noqa: E402

SIZE = 448
RECALL = ["usual", "rw", "sw_other"]
PAIR = ["usual", "usual_R6", "rw", "rw_R6", "sw_other", "sw_other_R6"]
HARM = ["usual", "rw"]


def load(root, split):
    rows = []
    files = sorted(glob.glob(os.path.join(root, "**", f"{split}-*.parquet"), recursive=True))
    assert files, f"no {split} parquet under {root}"
    for f in files:
        rows += pq.read_table(f).to_pylist()
    return sorted(rows, key=lambda r: r["id"])


def image(cell):
    return Image.open(io.BytesIO(cell["bytes"])).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--data", default=os.path.join(HERE, "..", "..", "data", "colorswap"))
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--route-n", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="print identities, timing and finiteness only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    P = Probe(H, R)
    rows = load(a.data, a.split)
    order = np.random.RandomState(13).permutation(len(rows))[:a.n]
    items = [rows[i] for i in order]
    S = collections.defaultdict(list)
    ident = collections.defaultdict(float)
    t0 = time.time()
    for k, it in enumerate(items):
        ims = [image(it["image_1"]), image(it["image_2"])]
        caps = [it["caption_1"], it["caption_2"]]
        other = image(items[(k + 1) % len(items)]["image_1"])
        tf = [H.features([im])[0] for im in ims]
        fo = H.features([other])[0]
        N = {"other": img_state(P, other, fo)}
        if k < a.route_n:
            found = identities(P, H, R, ims, tf, caps[0])
            found["I12_nomask"] = nomask_identity(P, ims, tf, caps[0])
            for key, v in found.items():
                ident[key] = max(ident[key], v)
            print("identities", {k_: round(v_, 8) for k_, v_ in ident.items()}, flush=True)
        m = collections.defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])

        def put(key, x, sc):
            m[key][x][x], m[key][x][1 - x] = sc[0], sc[1]
        for x in (0, 1):
            texts = (caps[x], caps[1 - x])
            tr = [WORD["recall"]["W1"].format(c=t) for t in texts]
            tp = [WORD["pair"]["W1"].format(c=t) for t in texts]
            put("alone", x, P.single([encode(H, [ims[x]], t, False) for t in tp], [tf[x]]))
            for arm, qs, first, second, names in (
                    ("recall", tr, (ims[x], tf[x]), (ims[1 - x], tf[1 - x]), RECALL),
                    ("pair", tp, (ims[1 - x], tf[1 - x]), (ims[x], tf[x]), PAIR),
                    ("harm", tp, (other, fo), (ims[x], tf[x]), HARM)):
                encs = [encode(H, [first[0], second[0]], t, False) for t in qs]
                for var, sc in variants(P, encs, [first[1], second[1]], N, names).items():
                    put(f"{arm}|{var}", x, sc)
        for key, v in m.items():
            S[key].append(v)
        print(f"item {k + 1}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    res = {"model": a.model, "dtype": a.dtype, "device": a.device, "split": a.split, "size": SIZE,
           "ids": [it["id"] for it in items], "env": hz.env_info(__file__), "identity": dict(ident),
           "s_per_item": (time.time() - t0) / len(items),
           "finite": bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values()))}
    if a.smoke:
        print(json.dumps({k: res[k] for k in ("identity", "finite", "s_per_item")}, indent=1))
        return
    res["scores"] = {k: np.asarray(v, float).tolist() for k, v in S.items()}
    res["describe"] = {k: describe(v) for k, v in S.items()}
    json.dump(res, open(os.path.join(a.out, "g13_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("done", a.out, flush=True)  # the gate is computed by scripts/e013_gate.py


if __name__ == "__main__":
    main()
