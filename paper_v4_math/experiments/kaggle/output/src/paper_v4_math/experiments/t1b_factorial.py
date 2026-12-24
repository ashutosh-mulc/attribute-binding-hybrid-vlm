"""T1b (math paper): all 16 open sets of the four order channels {y = yst, a = att, z = zst, p = pos}.
Pre-registration: paper_v4_math/experiments/README.md (T1b). Code path: t1_symmetry.configs (T1), unchanged.
An open set T maps to the switches (rY, mY, rZ, tie) of t1_symmetry, 1 = channel closed."""
import argparse
import collections
import hashlib
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t1_symmetry as t1  # noqa: E402  (puts code/qwen on the path)
import harness as hz  # noqa: E402
import metrics  # noqa: E402
import scenes  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import WORD, Probe, describe, encode  # noqa: E402

CH = "yazp"


def name(T):
    return "o_" + ("".join(c for c in CH if c in T) or "none")


SETS = [frozenset(s) for r in range(5) for s in itertools.combinations(CH, r)]
for T in SETS:
    t1.CFGS[name(T)] = tuple(0 if c in T else 1 for c in CH)  # (rY, mY, rZ, tie)
T1_SAME = {"null": frozenset(), "open_yst": frozenset("y"), "open_att": frozenset("a"), "open_zst": frozenset("z"),
           "open_pos": frozenset("p"), "rw": frozenset("azp"), "usual": frozenset(CH)}


def analysis(S, arm):
    Hs = {T: metrics.contrasts(np.asarray(S[f"{arm}|{name(T)}"], float))[0] for T in SETS}
    m = {T: sum((-1) ** (len(T) - len(U)) * Hs[U] for U in SETS if U <= T) for T in SETS}  # per scene
    phi = {c: sum(m[T] / len(T) for T in SETS if c in T) for c in CH}
    full = frozenset(CH)
    out = {"H": {name(T): metrics.boot(np.mean, Hs[T]) for T in SETS},
           "dividend": {name(T): metrics.boot(np.mean, m[T]) for T in SETS if T},
           "shapley": {c: metrics.boot(np.mean, phi[c]) for c in CH},
           "loo_drop": {c: metrics.boot(np.mean, Hs[full] - Hs[full - {c}]) for c in CH},
           "efficiency_err": float(np.abs(sum(phi[c] for c in CH) - (Hs[full] - Hs[frozenset()])).max())}
    return out, Hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--start", type=int, default=100)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    P = Probe(H, R)
    ids = scenes.DEV[a.start:a.start + a.n]

    def sha(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    res = {"model": a.model, "device": a.device, "scene_ids": ids, "switches": {name(T): t1.CFGS[name(T)] for T in SETS},
           "sha256": {f: sha(os.path.join(HERE, f)) for f in ("t1b_factorial.py", "t1_symmetry.py", "README.md")}}
    names = [name(T) for T in SETS]
    S = collections.defaultdict(list)
    t0 = time.time()
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
        tf = [H.features([im])[0] for im in ims]
        m = collections.defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])
        for x in (0, 1):
            for arm, order, word in (("recall", (x, 1 - x), "recall"), ("pair", (1 - x, x), "pair")):
                tx = [WORD[word]["W1"].format(c=t) for t in (caps[x], caps[1 - x])]
                out = t1.configs(P, [encode(H, [ims[order[0]], ims[order[1]]], t, False) for t in tx],
                                 [tf[order[0]], tf[order[1]]], names)
                for nm, scs in out.items():
                    m[f"{arm}|{nm}"][x][x], m[f"{arm}|{nm}"][x][1 - x] = scs
        for key, v in m.items():
            S[key].append(v)
        print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["s_per_scene"] = (time.time() - t0) / len(ids)
    res["finite"] = bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values()))
    if a.smoke:
        print(json.dumps({k_: res[k_] for k_ in ("finite", "s_per_scene")}))
        return
    res["scores"] = {k_: np.asarray(v, float).tolist() for k_, v in S.items()}
    res["describe"] = {k_: describe(v) for k_, v in S.items()}
    # T1b.0 determinism against T1
    t1d = json.load(open(os.path.join(HERE, "results", "T1", "t1_summary.json")))
    assert t1d["scene_ids"] == ids
    det = max(float(np.abs(np.asarray(t1d["scores"][f"{arm}|{c}"]) - np.asarray(S[f"{arm}|{name(T)}"])).max())
              for arm in ("recall", "pair") for c, T in T1_SAME.items())
    ana, Hs = {}, {}
    for arm in ("recall", "pair"):
        ana[arm], Hs[arm] = analysis(S, arm)
    full = frozenset(CH)
    hf = ana["recall"]["H"][name(full)][0]
    rec = {T: ana["recall"]["H"][name(T)] for T in SETS}
    pr = {T: ana["pair"]["H"][name(T)] for T in SETS}
    suff = [T for T in SETS if rec[T][0] >= 0.5 * hf and rec[T][1] > 0]
    kmin = min(len(T) for T in suff)
    rules = {"T1b.0": {"max_abs_diff": det, "pass": det <= 1e-4},
             "T1b.1": {"max_abs_H_without_y": max(abs(rec[T][0]) for T in SETS if "y" not in T),
                       "pass": all(abs(rec[T][0]) <= 0.25 * hf for T in SETS if "y" not in T)},
             "T1b.2": {"H_yz": rec[frozenset("yz")], "H_ya": rec[frozenset("ya")], "H_yp": rec[frozenset("yp")],
                       "pass": rec[frozenset("yz")][0] >= 0.5 * hf and rec[frozenset("yz")][1] > 0
                       and rec[frozenset("ya")][0] < 0.5 * hf and rec[frozenset("yp")][0] < 0.5 * hf},
             "minimal_sufficient": [name(T) for T in suff if len(T) == kmin],
             "T1b.3": {"corr": float(np.corrcoef([rec[T][0] for T in SETS], [pr[T][0] for T in SETS])[0, 1]),
                       "sign_violations": [name(T) for T in SETS if abs(rec[T][0]) >= 0.5 and rec[T][0] * pr[T][0] >= 0]}}
    rules["T1b.3"]["pass"] = rules["T1b.3"]["corr"] <= -0.9 and not rules["T1b.3"]["sign_violations"]
    res["analysis"] = ana
    res["rules"] = rules
    json.dump(res, open(os.path.join(a.out, "t1b_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
