"""T2 (math paper): can a layer-restricted rewind remove the unrelated-scene harm and keep the separation?
Pre-registration: paper_v4_math/experiments/README.md (T2 and the 12:30 addendum). Theory: BindingTheory/Decoupling.lean
(`orthogonal_supports`, `effects_surjective_iff`).

Machinery of E011/E012 (code/qwen g5.py Runner, g10.py Probe/encode/describe), imported; nothing shared is changed.
  harm   : unrelated O (image A of the next scene) first, target T second, question about the last image (pair W1);
           rows = T in {A, B}; usual, rw, rw_early, rw_mid, rw_late, rw_rest, each also with R6.
  alone  : T alone, pair W1 wording.
  recall : T first, its twin second, question about the first image (recall W1); usual and the five rewinds.
A rewind replaces the DeltaNet recurrent + conv states at the start of the second block by the prefix state S0, in
the listed decoder layers only (attention caches untouched).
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
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
sys.path.insert(0, os.path.join(ROOT, "code"))
import harness as hz  # noqa: E402
import metrics  # noqa: E402
import scenes  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import C0, WORD, Probe, describe, encode  # noqa: E402

REW = ["rw", "rw_early", "rw_mid", "rw_late", "rw_rest"]
HARM = ["usual"] + REW + [c + "_R6" for c in ["usual"] + REW]
RECALL = ["usual"] + REW
LIM = {"I_subset_none": 1e-4, "I_subset_all": 1e-4}


def layer_sets(n):
    t = n // 3
    return {"rw": None, "rw_early": set(range(0, t)), "rw_mid": set(range(t, 2 * t)), "rw_late": set(range(2 * t, n)),
            "rw_rest": set(range(t, n))}


def variants(P, encs, feats, names, extra=None):
    """{name: [score per text]}; a trailing "_R6" adds the question mask on the first block. `extra` maps further
    names to layer sets (identity checks)."""
    H, R = P.H, P.R
    g = P.layout(encs[0])
    s_p, lq, s_q, e_q = g["s_p"], g["lq"], g["s_q"], g["e_q"]
    assert s_p == C0 and s_q == lq and e_q - s_q == lq - s_p, g
    for e_ in encs:
        assert torch.equal(e_["input_ids"][0][:e_q], encs[0]["input_ids"][0][:e_q])
    E = [H.embed(e_, feats) for e_ in encs]
    emb, pos = E[0]
    S0 = R.run(None, emb, pos, 0, C0)[0]
    A = R.run(None, emb, pos, 0, lq)[0]
    sets = dict(layer_sets(len(H.layer_types)), **(extra or {}))
    cache = {"usual": A}
    out = {}
    for name in names:
        base, r6 = (name[:-3], True) if name.endswith("_R6") else (name, False)
        if base not in cache:
            cache[base] = H.mix_cache(A, S0, "gdn", layers=sets[base])
        out[name] = P.cont(cache[base], E, s_q, e_q, cap_cols=(C0, lq) if r6 else None)
    return out


def rules(S):
    """The pre-registered readings (README T2 + addendum)."""
    def Hs(k):
        return metrics.contrasts(np.asarray(S[k], float))[0]

    def strict(k):
        return metrics.decisions(np.asarray(S[k], float))["strict"].astype(float)

    ha, hu, hu6 = Hs("alone"), Hs("harm|usual"), Hs("harm|usual_R6")
    out = {"harm": metrics.boot(lambda a, u: np.mean(a - u), ha, hu),
           "harm_R6": metrics.boot(lambda a, u: np.mean(a - u), ha, hu6)}
    inf = {"nomask": out["harm"][1] > 0 or out["harm"][2] < 0, "R6": out["harm_R6"][1] > 0 or out["harm_R6"][2] < 0}
    out["informative"] = inf
    ratio = lambda x, u, a: np.mean(x - u) / np.mean(a - u)  # noqa: E731
    rho, rho6, cost = {}, {}, {}
    for X in REW:
        rho[X] = metrics.boot(ratio, Hs(f"harm|{X}"), hu, ha)
        rho6[X] = metrics.boot(ratio, Hs(f"harm|{X}_R6"), hu6, ha)
        cost[X] = metrics.boot(lambda u, x: np.mean(u - x), strict("recall|usual"), strict(f"recall|{X}"))
    out.update(rho=rho, rho_R6=rho6, sep_cost=cost)
    versions = [v for v, r in (("nomask", rho), ("R6", rho6)) if inf[v]]
    later = ["rw_mid", "rw_late", "rw_rest"]
    dec = [(v, X) for v in versions for X in later
           if (rho if v == "nomask" else rho6)[X][0] >= 0.5 and (rho if v == "nomask" else rho6)[X][1] >= 0.25
           and cost[X][0] <= 0.10 and cost[X][2] <= 0.20]
    shared = [v for v in versions
              if (rho if v == "nomask" else rho6)["rw_early"][0] >= 0.5
              and (rho if v == "nomask" else rho6)["rw_early"][1] >= 0.25
              and all((rho if v == "nomask" else rho6)[X][0] <= 0.25 for X in later)]
    if not versions:
        reading = "uninformative"
    elif dec and shared:
        reading = "mixed (both readings hold in different versions)"
    elif dec:
        reading = "layer-decoupled"
    elif shared:
        reading = "shared"
    else:
        reading = "mixed"
    out.update(decoupled_by=dec, shared_in=shared, reading=reading)
    return out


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
    n_layers = len(H.layer_types)

    def sha(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    res = {"model": a.model, "dtype": a.dtype, "device": a.device, "split": "dev", "scene_ids": ids,
           "layer_sets": {k: (sorted(v) if v is not None else "all") for k, v in layer_sets(n_layers).items()},
           "env": hz.env_info(os.path.join(ROOT, "code", "qwen", "g10.py")),
           "sha256": {f: sha(os.path.join(HERE, f)) for f in ("t2_layers.py", "README.md")}}
    S = collections.defaultdict(list)
    ident = collections.defaultdict(float)
    t0 = time.time()
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
        tf = [H.features([im])[0] for im in ims]
        other = scenes.images(scenes.scene(ids[(k + 1) % len(ids)]))[0]
        fo = H.features([other])[0]
        m = collections.defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])
        for x in (0, 1):
            tp = [WORD["pair"]["W1"].format(c=t) for t in (caps[x], caps[1 - x])]
            encs = [encode(H, [other, ims[x]], t, False) for t in tp]
            check = k < a.route_n and x == 0
            extra = {"none": set(), "all": set(range(n_layers))} if check else None
            out = variants(P, encs, [fo, tf[x]], HARM + (["none", "all"] if check else []), extra)
            if check:
                ident["I_subset_none"] = max(ident["I_subset_none"],
                                             max(abs(u - v) for u, v in zip(out.pop("none"), out["usual"])))
                ident["I_subset_all"] = max(ident["I_subset_all"],
                                            max(abs(u - v) for u, v in zip(out.pop("all"), out["rw"])))
                print("identities", {k_: float(f"{v_:.3g}") for k_, v_ in ident.items()}, flush=True)
            for var, scs in out.items():
                m[f"harm|{var}"][x][x], m[f"harm|{var}"][x][1 - x] = scs
            scs = P.single([encode(H, [ims[x]], t, False) for t in tp], [tf[x]])
            m["alone"][x][x], m["alone"][x][1 - x] = scs
            tr = [WORD["recall"]["W1"].format(c=t) for t in (caps[x], caps[1 - x])]
            out = variants(P, [encode(H, [ims[x], ims[1 - x]], t, False) for t in tr], [tf[x], tf[1 - x]], RECALL)
            for var, scs in out.items():
                m[f"recall|{var}"][x][x], m[f"recall|{var}"][x][1 - x] = scs
        for key, v in m.items():
            S[key].append(v)
        print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["timing_s"] = time.time() - t0
    res["s_per_scene"] = res["timing_s"] / len(ids)
    res["identity"] = dict(ident)
    res["identity_ok"] = bool(all(v <= LIM[k_] for k_, v in ident.items()))
    res["finite"] = bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values()))
    if a.smoke:
        print(json.dumps({k_: res[k_] for k_ in ("identity", "identity_ok", "finite", "s_per_scene")}, indent=1))
        return
    res["scores"] = {k_: np.asarray(v, float).tolist() for k_, v in S.items()}
    res["describe"] = {k_: describe(v) for k_, v in S.items()}
    res["rules"] = rules(S)
    json.dump(res, open(os.path.join(a.out, "t2_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
