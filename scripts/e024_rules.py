"""E024 gate G24 (dev) and rules (test), from code/qwen/g24.py outputs. numpy only.

    uv run -q --no-project --with numpy -- python scripts/e024_rules.py <out.json> <g24_*.json> [...]

Measures and criteria are E019's, taken from scripts/e021_rules.py. Judged per job: T0 the model follows the words,
R0 the reset removes it, and, only if R0, R1 the carrier (as E021) and R1b another passage's state restores it.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics  # noqa: E402
from e021_rules import ci, measures  # noqa: E402

SAME = {"I24_noop", "I24_parts"}


def compute(sh):
    same, cross = (1e-4, 1e-3) if sh["dtype"] == "float32" else (1e-3, 0.10)
    valid = bool(sh["finite"] and all(v <= (same if k in SAME else cross) for k, v in sh["identity"].items()))
    m = {c: measures(sh["scores"], "", c) for c in sh["conds"]}
    b0, s0 = m["usual"]
    C = {c: {"both": ci(b), "sens": ci(s), "ratio": [float(v) for v in metrics.boot(
        lambda x, y: np.mean(x) / np.mean(y), s, s0)]} for c, (b, s) in m.items()}
    follows = bool(C["usual"]["both"][0] >= 0.60 and C["usual"]["sens"][1] > 0)
    loses = lambda c: bool(C[c]["both"][0] <= 0.10 and abs(C[c]["ratio"][0]) <= 0.10 and C[c]["ratio"][1] >= -0.15
                           and C[c]["ratio"][2] <= 0.15)
    keeps = lambda c: bool(C[c]["ratio"][0] >= 0.75 and C[c]["ratio"][1] >= 0.65
                           and C[c]["both"][0] >= C["usual"]["both"][0] - 0.10)
    weak = lambda c: bool(C[c]["ratio"][0] <= 0.25 and C[c]["ratio"][2] <= 0.35)
    removes = loses("rw") if follows else None
    carrier = another = None
    if removes:
        rl, rk, cl, ck = loses("rw_rec"), keeps("rw_rec"), loses("rw_conv"), keeps("rw_conv")
        carrier = ("recurrent" if rl and ck else "convolution" if cl and rk else "either part keeps it" if rk and ck
                   else "both parts needed" if rl and cl else "mixed")
        another = "restores" if keeps("sw_passage") else "does not restore" if weak("sw_passage") else "partial"
    return {"model": sh["model"], "split": sh["split"], "n": sh["n"], "valid": valid, "identity": sh["identity"],
            "conditions": C, "T0_follows_words": follows, "R0_reset_removes": removes, "R1_carrier": carrier,
            "R1b_another_restores": another, "c1": follows}


if __name__ == "__main__":
    res = []
    for p in sys.argv[2:]:
        g = compute(json.load(open(p)))
        res.append(g)
        print(f"== {g['model']} {g['split']} n {g['n']} valid {g['valid']} {g['identity']}")
        print(f"  T0 {g['T0_follows_words']} R0 {g['R0_reset_removes']} R1 {g['R1_carrier']} R1b {g['R1b_another_restores']}")
        for c, v in g["conditions"].items():
            print(f"    {c:10s} both {v['both'][0]:.2f}  sens {v['sens'][0]:6.2f}  ratio {v['ratio'][0]:5.2f} "
                  f"[{v['ratio'][1]:5.2f}, {v['ratio'][2]:5.2f}]")
    if any(g["split"] == "squad_gate" for g in res):
        dev = [g for g in res if g["split"] == "squad_gate"]
        print("G24 per job:", {g["model"].split("/")[-1]: bool(g["valid"] and g["c1"]) for g in dev})
        print("G24 pass:", all(g["valid"] and g["c1"] for g in dev))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
