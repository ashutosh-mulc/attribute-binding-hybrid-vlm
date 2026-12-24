"""E011: is the DeltaNet state an image inherits a "something came before" marker, or does it carry the first image?
(experiments/E011-neutral-state/README.md)

Machinery as E007/E010 (g5.py Runner and g10.py Probe/encode, imported, not changed): every image is encoded on its own,
each condition runs a prefix, the second image's block, then every question text from copies of the cache. Prompt format
U only (images back to back, no labels), the E007 wording.

First image P, second image Q. At the start of Q's block the DeltaNet recurrent + conv states are replaced (the attention
cache is never touched):
  usual     the state after chat prefix + P
  rw        the state after the chat prefix only (the E007 rewind)
  sw_blank  the state after chat prefix + a blank 256-px image
  sw_other  the state after chat prefix + an unrelated scene (the next dev scene's first image)
  rw_e/m/l  as rw, only in DeltaNet layers 0-7 / 8-15 / 16-23 (the rest keep P's state)   [prenominal frame only]
  rw_R6     rw, and the question/answer tokens cannot attend to P's block                  [prenominal frame only]
Arms
  recall  the question is about the FIRST image P; Q = P's colour-swapped twin.
  pair    the question is about the LAST image Q (the target); P = Q's twin.
Caption frames: prenominal (all earlier runs), predicative, participle (code/synth.py FRAMES). The paraphrases run
usual, rw, sw_blank, sw_other only; the wrong-colour control is scored in the prenominal frame only.
Quadruple rows = the asked-about image of a scene in {A, B}, columns = captions A, B (as g10.py).

Identities (first --route-n scenes, recall layout, prenominal true caption): I11_split (one chunk vs the split at Q's
block), I11_noop (states mixed in from a second prefill), I11_selfstate (the state computed for P alone, the path used
for sw_blank/sw_other, mixed in: must equal usual), all <= 1e-4 in float32; I11_plain (chunked vs the plain HF forward)
<= 1e-3.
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
import metrics  # noqa: E402
import scenes  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import C0, WORD, Probe, describe, encode  # noqa: E402

LIM = {"I11_split": 1e-4, "I11_noop": 1e-4, "I11_selfstate": 1e-4, "I11_plain": 1e-3}
FRAMES = ["prenominal", "predicative", "participle"]
BASIC = ["usual", "rw", "sw_blank", "sw_other"]
THIRDS = {"e": range(0, 8), "m": range(8, 16), "l": range(16, 24)}


def img_state(P, img, feat):
    """The cache after chat prefix + one image block (what the state holds when that image is the first image)."""
    H, R = P.H, P.R
    enc = encode(H, [img], 'Does the input show "x"? Please answer yes or no.', False)
    (ps, pe), = H.image_spans(enc)
    emb, pos = H.embed(enc, [feat])
    return R.run(None, emb, pos, 0, pe + 1)[0]


def variants(P, encs, feats, N, full):
    """First block P = images[0], second block Q = images[1]; returns {variant: [score per text]}."""
    H, R = P.H, P.R
    g = P.layout(encs[0])
    s_q, e_q, lq = g["s_q"], g["e_q"], g["lq"]
    assert s_q == lq == g["lq"] and s_q > C0
    for e_ in encs:
        assert torch.equal(e_["input_ids"][0][:e_q], encs[0]["input_ids"][0][:e_q])
    E = [H.embed(e_, feats) for e_ in encs]
    emb, pos = E[0]
    S0 = R.run(None, emb, pos, 0, C0)[0]
    A = R.run(None, emb, pos, 0, lq)[0]  # chat prefix + P's block
    caches = {"usual": A, "rw": H.mix_cache(A, S0, "gdn"),
              "sw_blank": H.mix_cache(A, N["blank"], "gdn"), "sw_other": H.mix_cache(A, N["other"], "gdn")}
    if full:
        for name, ls in THIRDS.items():
            caches["rw_" + name] = H.mix_cache(A, S0, "gdn", layers=set(ls))
    out = {k: P.cont(c, E, s_q, e_q) for k, c in caches.items()}
    if full:
        out["rw_R6"] = P.cont(caches["rw"], E, s_q, e_q, cap_cols=(C0, lq))
    return out


def identities(P, H, R, ims, tf, cap):
    enc = encode(H, [ims[0], ims[1]], WORD["recall"]["W1"].format(c=cap), False)
    feats = [tf[0], tf[1]]
    g = P.layout(enc)
    s_q, e_q = g["s_q"], g["e_q"]
    E = [H.embed(enc, feats)]
    emb, pos = E[0]
    whole = R.run(None, emb, pos, 0, s_q)[0]
    v_whole = P.cont(whole, E, s_q, e_q)[0]
    A1 = R.run(None, emb, pos, 0, s_q)[0]
    A2 = R.run(None, emb, pos, 0, s_q)[0]
    Asp = R.run(None, emb, pos, 0, C0)[0]
    v_split = P.cont(R.run(Asp, emb, pos, C0, g["lq"])[0], E, s_q, e_q)[0]  # prefix and P's block as two chunks
    v_noop = P.cont(H.mix_cache(A1, A2, "gdn"), E, s_q, e_q)[0]
    v_self = P.cont(H.mix_cache(A1, img_state(P, ims[0], tf[0]), "gdn"), E, s_q, e_q)[0]
    v_plain = H.score_feats(enc, feats)
    return {"I11_split": abs(v_whole - v_split), "I11_noop": abs(v_whole - v_noop),
            "I11_selfstate": abs(v_whole - v_self), "I11_plain": abs(v_whole - v_plain)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--start", type=int, default=100, help="index into the dev seeds 2000-2149")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--route-n", type=int, default=1)
    ap.add_argument("--smoke", action="store_true", help="print identities, timing and finiteness only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    P = Probe(H, R)
    ids = scenes.DEV[a.start:a.start + a.n]
    assert len(ids) == a.n, (len(ids), a.n)
    root = os.path.join(HERE, "..", "..")

    def sha(p):
        p = os.path.join(root, p)
        return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    res = {"model": a.model, "dtype": a.dtype, "device": a.device, "split": "dev", "scene_ids": ids,
           "env": hz.env_info(__file__),
           "sha256": {f: sha(f"code/qwen/{f}") for f in ("g11.py", "g10.py", "g5.py", "harness.py")}
           | {"README": sha("experiments/E011-neutral-state/README.md")}}
    blank = scenes.blank(scenes.BASE)
    Nblank = img_state(P, blank, H.features([blank])[0])
    S = collections.defaultdict(list)
    REP = collections.defaultdict(list)
    ident = {}
    t0 = time.time()
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = {f: [scenes.caption(sc["objs"], f), scenes.caption(sc["swap"], f)] for f in FRAMES}
        reps = [scenes.replacement(sc, "objs"), scenes.replacement(sc, "swap")]
        tf = [H.features([im])[0] for im in ims]
        other = scenes.images(scenes.scene(ids[(k + 1) % len(ids)]))[0]
        N = {"blank": Nblank, "other": img_state(P, other, H.features([other])[0])}
        if k < a.route_n:
            for key, v in identities(P, H, R, ims, tf, caps["prenominal"][0]).items():
                ident[key] = max(ident.get(key, 0.0), v)
            print("identities", {k_: round(v_, 8) for k_, v_ in ident.items()}, flush=True)
        m = collections.defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])
        rp = collections.defaultdict(lambda: [False, False])

        def put(key, x, sc3):
            m[key][x][x], m[key][x][1 - x] = sc3[0], sc3[1]
            if len(sc3) == 3:
                rp[key][x] = bool(sc3[0] > sc3[2])
        for x in (0, 1):
            for f in FRAMES:
                full = f == "prenominal"
                tr = [WORD["recall"]["W1"].format(c=t) for t in (caps[f][x], caps[f][1 - x])]
                if full:
                    tr.append(WORD["recall"]["W1"].format(c=reps[x]))
                tp = [WORD["pair"]["W1"].format(c=t) for t in (caps[f][x], caps[f][1 - x])]
                out = variants(P, [encode(H, [ims[x], ims[1 - x]], t, False) for t in tr], [tf[x], tf[1 - x]], N, full)
                for var, scs in out.items():
                    put(f"recall|{f}|{var}", x, scs)
                out = variants(P, [encode(H, [ims[1 - x], ims[x]], t, False) for t in tp], [tf[1 - x], tf[x]], N, full)
                for var, scs in out.items():
                    put(f"pair|{f}|{var}", x, scs)
        for key, v in m.items():
            S[key].append(v)
        for key, v in rp.items():
            if key.startswith("recall") and "prenominal" in key:
                REP[key].append(v)
        print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["timing_s"] = time.time() - t0
    res["s_per_scene"] = res["timing_s"] / len(ids)
    res["identity"] = ident
    res["identity_ok"] = bool(all(v <= LIM[k] for k, v in ident.items()))
    res["finite"] = bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values()))
    res["n_conditions"] = len(S)
    if a.smoke:
        print(json.dumps({"identity": ident, "identity_ok": res["identity_ok"], "finite": res["finite"],
                          "n_conditions": len(S), "s_per_scene": res["s_per_scene"]}, indent=1))
        return
    res["scores"] = {k: np.asarray(v, float).tolist() for k, v in S.items()}
    res["replacement_acc"] = {k: float(np.mean(v)) for k, v in REP.items()}
    res["describe"] = {k: describe(v) for k, v in S.items()}
    json.dump(res, open(os.path.join(a.out, "g11_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("done", a.out, flush=True)  # the gate is computed by scripts/e011_gate.py from the saved scores


if __name__ == "__main__":
    main()
