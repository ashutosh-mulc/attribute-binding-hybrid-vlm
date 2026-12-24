"""T1 (math paper): the exact order-symmetry null and the channels that carry order.
Pre-registration: paper_v4_math/experiments/README.md (T1). Theorem: BindingTheory/Hybrid/Layout.lean `order_symmetry`.

Machinery of E010/E012/E015 (code/qwen: g5.py Runner, g10.py Probe/encode/describe, harness, scenes), imported; nothing
shared is changed. Two twin images P (first block) and Q (second block), format U (images back to back), wording W1.
Four switches; each CLOSES one channel by which the question could learn the order of the two images:
  rY   Q's block starts from S0 (DeltaNet recurrent + conv states after the 3-token chat prefix) instead of the state
       left by P (the E007 rewind)                                                   -> channel "yst" closed
  mY   Q's tokens cannot attend to P's block, delimiters included (image mask)       -> channel "att" closed
  rZ   the question's tokens start from S0 instead of the state left by Q            -> channel "zst" closed
  tie  Q's block gets P's M-RoPE position ids                                         -> channel "pos" closed
null = all closed (the theorem's premise: scores of (A,B) and (B,A) must coincide); open_X = null with X open;
rw = only yst closed (E007 rewind); usual = all open.
Arms: recall (question about the first image, Q = P's twin) and pair (question about the last image, P = Q's twin).
Quadruple rows = the asked-about image in {A, B}, columns = captions A, B.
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
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
sys.path.insert(0, os.path.join(ROOT, "code"))
import harness as hz  # noqa: E402
import scenes  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import C0, WORD, Probe, describe, encode  # noqa: E402

# name: (rY, mY, rZ, tie); 1 = the switch is on = the channel is closed
CFGS = {"null": (1, 1, 1, 1), "open_yst": (0, 1, 1, 1), "open_att": (1, 0, 1, 1), "open_zst": (1, 1, 0, 1),
        "open_pos": (1, 1, 1, 0), "rw": (1, 0, 0, 0), "usual": (0, 0, 0, 0)}
LIM = {"I_usual_path": 1e-4, "I_mask_noop": 1e-4, "I_mix_noop": 1e-4}


def configs(P, encs, feats, names):
    """{config: [score per text]} for two images (block P then block Q) and the texts of `encs`."""
    H, R = P.H, P.R
    g = P.layout(encs[0])
    s_p, lq, s_q, e_q = g["s_p"], g["lq"], g["s_q"], g["e_q"]
    assert s_p == C0 and s_q == lq and e_q - s_q == lq - s_p, g  # format U, equal blocks
    for e_ in encs:
        assert torch.equal(e_["input_ids"][0][:e_q], encs[0]["input_ids"][0][:e_q])
    E = [H.embed(e_, feats) for e_ in encs]
    emb, pos = E[0]
    S0 = R.run(None, emb, pos, 0, C0)[0]
    A = R.run(None, emb, pos, 0, lq)[0]
    nq = e_q - s_q
    blocks, out = {}, {}
    for name in names:
        rY, mY, rZ, tie = CFGS[name]
        key = (rY, mY, tie)
        if key not in blocks:
            start = H.mix_cache(A, S0, "gdn") if rY else copy.deepcopy(A)
            pq = pos.clone()
            if tie:
                pq[:, :, s_q:e_q] = pos[:, :, s_p:lq]
            mask = R.mask(s_q, nq, rows=list(range(nq)), cols=(s_p, lq)) if mY else None
            blocks[key] = R.run(start, emb, pq, s_q, e_q, mask=mask)[0]
        base = H.mix_cache(blocks[key], S0, "gdn") if rZ else blocks[key]
        out[name] = [R.run(copy.deepcopy(base), emb_j, pos_j, e_q, emb_j.shape[1], logits=True)[1]
                     for emb_j, pos_j in E]
    return out


def identities(P, ims, tf, cap):
    """Same-route checks of the new code path (recall layout, true caption)."""
    H, R = P.H, P.R
    enc = encode(H, [ims[0], ims[1]], WORD["recall"]["W1"].format(c=cap), False)
    g = P.layout(enc)
    s_p, lq, s_q, e_q = g["s_p"], g["lq"], g["s_q"], g["e_q"]
    E = [H.embed(enc, [tf[0], tf[1]])]
    emb, pos = E[0]
    A = R.run(None, emb, pos, 0, lq)[0]
    ref = P.cont(A, E, s_q, e_q)[0]  # the E010/E012 path
    mine = configs(P, [enc], [tf[0], tf[1]], ["usual"])["usual"][0]
    nq = e_q - s_q
    m0 = R.mask(s_q, nq, rows=list(range(nq)), cols=(s_p, s_p))  # blocks nothing
    c = R.run(copy.deepcopy(A), emb, pos, s_q, e_q, mask=m0)[0]
    masked = R.run(c, emb, pos, e_q, emb.shape[1], logits=True)[1]
    A2 = R.run(None, emb, pos, 0, lq)[0]
    c = R.run(H.mix_cache(A, A2, "gdn"), emb, pos, s_q, e_q)[0]
    mixed = R.run(c, emb, pos, e_q, emb.shape[1], logits=True)[1]
    return {"I_usual_path": abs(ref - mine), "I_mask_noop": abs(ref - masked), "I_mix_noop": abs(ref - mixed)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--start", type=int, default=100, help="index into the dev seeds 2000-2149")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--route-n", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="identities, timing and finiteness only; no score printed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    P = Probe(H, R)
    ids = scenes.DEV[a.start:a.start + a.n]
    assert len(ids) == a.n

    def sha(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    res = {"model": a.model, "dtype": a.dtype, "device": a.device, "split": "dev", "scene_ids": ids,
           "configs": CFGS, "env": hz.env_info(os.path.join(ROOT, "code", "qwen", "g10.py")),
           "sha256": {f: sha(os.path.join(HERE, f)) for f in ("t1_symmetry.py", "README.md")}}
    S = collections.defaultdict(list)
    ident = collections.defaultdict(float)
    asym = collections.defaultdict(list)  # per scene: max |s(A,B;c) - s(B,A;c)| over captions, per config and arm
    t0 = time.time()
    names = list(CFGS)
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
        tf = [H.features([im])[0] for im in ims]
        if k < a.route_n:
            for key, v in identities(P, ims, tf, caps[0]).items():
                ident[key] = max(ident[key], v)
            print("identities", {k_: float(f"{v_:.3g}") for k_, v_ in ident.items()}, flush=True)
        m = collections.defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])
        for x in (0, 1):
            tr = [WORD["recall"]["W1"].format(c=t) for t in (caps[x], caps[1 - x])]
            out = configs(P, [encode(H, [ims[x], ims[1 - x]], t, False) for t in tr], [tf[x], tf[1 - x]], names)
            for nm, scs in out.items():
                m[f"recall|{nm}"][x][x], m[f"recall|{nm}"][x][1 - x] = scs
            tp = [WORD["pair"]["W1"].format(c=t) for t in (caps[x], caps[1 - x])]
            out = configs(P, [encode(H, [ims[1 - x], ims[x]], t, False) for t in tp], [tf[1 - x], tf[x]], names)
            for nm, scs in out.items():
                m[f"pair|{nm}"][x][x], m[f"pair|{nm}"][x][1 - x] = scs
        for key, v in m.items():
            S[key].append(v)
            v = np.asarray(v)
            asym[key].append(float(max(abs(v[0, 0] - v[1, 0]), abs(v[0, 1] - v[1, 1]))))
        print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["timing_s"] = time.time() - t0
    res["s_per_scene"] = res["timing_s"] / len(ids)
    res["identity"] = dict(ident)
    res["identity_ok"] = bool(all(v <= LIM[k_] for k_, v in ident.items()))
    res["finite"] = bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values()))
    res["null_asym_max"] = {arm: float(max(asym[f"{arm}|null"])) for arm in ("recall", "pair")}
    if a.smoke:  # premise check only (T1.0 on a non-scored scene); no open/usual score is printed
        print(json.dumps({k_: res[k_] for k_ in ("identity", "identity_ok", "finite", "s_per_scene",
                                                  "null_asym_max")}, indent=1))
        return
    res["scores"] = {k_: np.asarray(v, float).tolist() for k_, v in S.items()}
    res["order_asymmetry"] = dict(asym)
    res["describe"] = {k_: describe(v) for k_, v in S.items()}
    json.dump(res, open(os.path.join(a.out, "t1_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
