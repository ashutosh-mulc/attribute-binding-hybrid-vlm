"""E012: test-scene run of the neutral-state swap, with the question mask, and of the early-layer rewind
(experiments/E012-state-swap/README.md). Machinery of g11.py (img_state, identities) and g10.py (Probe, encode).

First image P, second image Q. At the start of Q's block the DeltaNet recurrent + conv states are replaced; the
attention cache is never touched. R6 = the question/answer tokens cannot attend to P's block.
  recall (question about P; Q = P's twin):  usual, rw, sw_other, sw_blank, rw_early, rw_rest
  pair (question about Q; P = Q's twin):    usual, rw, sw_other, sw_blank, rw_early, rw_rest, and each of
                                            usual / rw / sw_other / sw_blank with R6
  predicative caption frame:                recall usual, rw, sw_other
rw_early = rw in the first third of the decoder layers (0.8B: 0-7, 4B: 0-9), rw_rest = rw in the other layers.
"""
import argparse
import collections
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
from g10 import C0, WORD, Probe, describe, encode  # noqa: E402
from g11 import identities, img_state  # noqa: E402


def variants(P, encs, feats, N, names):
    """{name: [score per text]} for the variant names; a trailing "_R6" adds the question mask."""
    H, R = P.H, P.R
    g = P.layout(encs[0])
    s_q, e_q, lq = g["s_q"], g["e_q"], g["lq"]
    assert s_q == lq > C0
    for e_ in encs:
        assert torch.equal(e_["input_ids"][0][:e_q], encs[0]["input_ids"][0][:e_q])
    E = [H.embed(e_, feats) for e_ in encs]
    emb, pos = E[0]
    S0 = R.run(None, emb, pos, 0, C0)[0]
    A = R.run(None, emb, pos, 0, lq)[0]
    n = len(H.layer_types)
    cache = {"usual": A}
    make = {"rw": lambda: H.mix_cache(A, S0, "gdn"),
            "sw_other": lambda: H.mix_cache(A, N["other"], "gdn"),
            "sw_blank": lambda: H.mix_cache(A, N["blank"], "gdn"),
            "rw_early": lambda: H.mix_cache(A, S0, "gdn", layers=set(range(0, n // 3))),
            "rw_rest": lambda: H.mix_cache(A, S0, "gdn", layers=set(range(n // 3, n)))}
    out = {}
    for name in names:
        base, r6 = (name[:-3], True) if name.endswith("_R6") else (name, False)
        if base not in cache:
            cache[base] = make[base]()
        out[name] = P.cont(cache[base], E, s_q, e_q, cap_cols=(C0, lq) if r6 else None)
    return out


RECALL = ["usual", "rw", "sw_other", "sw_blank", "rw_early", "rw_rest"]
PAIR = RECALL + ["usual_R6", "rw_R6", "sw_other_R6", "sw_blank_R6"]
PARA = ["usual", "rw", "sw_other"]


def nomask_identity(P, ims, tf, cap):
    """A question mask that blocks nothing must reproduce the default forward."""
    H, R = P.H, P.R
    enc = encode(H, [ims[0], ims[1]], WORD["recall"]["W1"].format(c=cap), False)
    g = P.layout(enc)
    E = [H.embed(enc, [tf[0], tf[1]])]
    A = R.run(None, *E[0], 0, g["lq"])[0]
    a = P.cont(A, E, g["s_q"], g["e_q"])[0]
    b = P.cont(A, E, g["s_q"], g["e_q"], cap_cols=(C0, C0))[0]
    return abs(a - b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--start", type=int, default=600)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--route-n", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    P = Probe(H, R)
    ids = (scenes.DEV if a.split == "dev" else scenes.TEST)[a.start:a.start + a.n]
    assert len(ids) == a.n, (len(ids), a.n)

    def sha(p):
        p = os.path.join(HERE, p)
        return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    res = {"model": a.model, "dtype": a.dtype, "device": a.device, "split": a.split, "scene_ids": ids,
           "n_layers": len(H.layer_types), "env": hz.env_info(__file__),
           "sha256": {f: sha(f) for f in ("g12.py", "g11.py", "g10.py", "g5.py", "harness.py")}}
    blank = scenes.blank(scenes.BASE)
    Nblank = img_state(P, blank, H.features([blank])[0])
    S = collections.defaultdict(list)
    ident = collections.defaultdict(float)
    t0 = time.time()
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = {f: [scenes.caption(sc["objs"], f), scenes.caption(sc["swap"], f)] for f in ("prenominal", "predicative")}
        tf = [H.features([im])[0] for im in ims]
        other = scenes.images(scenes.scene(ids[(k + 1) % len(ids)]))[0]
        N = {"blank": Nblank, "other": img_state(P, other, H.features([other])[0])}
        if k < a.route_n:
            found = identities(P, H, R, ims, tf, caps["prenominal"][0])
            found["I12_nomask"] = nomask_identity(P, ims, tf, caps["prenominal"][0])
            for key, v in found.items():
                ident[key] = max(ident[key], v)
            print("identities", {k_: round(v_, 8) for k_, v_ in ident.items()}, flush=True)
        m = collections.defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])
        for x in (0, 1):
            for f in ("prenominal", "predicative"):
                full = f == "prenominal"
                tr = [WORD["recall"]["W1"].format(c=t) for t in (caps[f][x], caps[f][1 - x])]
                out = variants(P, [encode(H, [ims[x], ims[1 - x]], t, False) for t in tr], [tf[x], tf[1 - x]], N,
                               RECALL if full else PARA)
                for var, scs in out.items():
                    m[f"recall|{f}|{var}"][x][x], m[f"recall|{f}|{var}"][x][1 - x] = scs
                if full:
                    tp = [WORD["pair"]["W1"].format(c=t) for t in (caps[f][x], caps[f][1 - x])]
                    out = variants(P, [encode(H, [ims[1 - x], ims[x]], t, False) for t in tp], [tf[1 - x], tf[x]], N,
                                   PAIR)
                    for var, scs in out.items():
                        m[f"pair|{f}|{var}"][x][x], m[f"pair|{f}|{var}"][x][1 - x] = scs
        for key, v in m.items():
            S[key].append(v)
        if k % 10 == 9 or k < 3:
            print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["timing_s"] = time.time() - t0
    res["s_per_scene"] = res["timing_s"] / len(ids)
    res["identity"] = dict(ident)
    res["finite"] = bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values()))
    res["scores"] = {k: np.asarray(v, float).tolist() for k, v in S.items()}
    res["describe"] = {k: describe(v) for k, v in S.items()}
    json.dump(res, open(os.path.join(a.out, "g12_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("identity", res["identity"], "finite", res["finite"], "s/scene", round(res["s_per_scene"], 1))
    print("done", a.out, flush=True)  # rules are computed locally by scripts/e012_rules.py


if __name__ == "__main__":
    main()
