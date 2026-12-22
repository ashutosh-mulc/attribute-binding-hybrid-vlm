"""E014 rules T0-T5 from the saved scores of code/qwen/g13.py.  usage: e014_rules.py <out.json> <g13_summary.json>"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

sh = json.load(open(sys.argv[2]))
assert sh["split"] == "test" and len(sh["ids"]) == 300
S = sh["scores"]
same, plain = (1e-4, 1e-3) if sh["dtype"] == "float32" else (1e-3, 0.10)
CROSS = {"I11_plain", "I11_split"}  # different-route identities (DECISIONS.md D17)
valid = bool(sh["finite"] and all(v <= (plain if k in CROSS else same) for k, v in sh["identity"].items()))
dec = lambda k, m="strict": metrics.decisions(np.asarray(S[k], float))[m].astype(float)


def diff(a, b):
    u, r = dec(a), dec(b)
    pt, lo, hi = metrics.boot(lambda x, y: np.mean(x - y), u, r)
    return {"a": float(u.mean()), "b": float(r.mean()), "diff": float(pt), "ci": [float(lo), float(hi)]}


g = {"model": sh["model"], "n": len(sh["ids"]), "valid": valid, "identity": sh["identity"]}
ap, ast = float(dec("alone", "pairing").mean()), float(dec("alone").mean())
g["T0"] = {"pairing": ap, "strict": ast, "pass": bool(ap >= 0.85 and ast >= 0.65)}
t1 = diff("recall|usual", "recall|rw")
g["T1"] = {**t1, "pass": bool(t1["a"] >= 0.60 and t1["diff"] >= 0.50 and t1["ci"][0] >= 0.40)}
t2 = diff("recall|usual", "recall|sw_other")
g["T2"] = {**t2, "pass": bool(t2["diff"] <= 0.20 and t2["ci"][1] <= 0.25)}
pu = float(dec("pair|usual").mean())
g["T3"] = {"strict": pu, "pass": bool(pu <= 0.40)}
pm = float(dec("pair|usual_R6").mean())
g["T4"] = {"strict": pm, "pass": bool(pm >= 0.65)}
t5 = diff("alone", "harm|usual")
g["T5"] = {**t5, "pass": bool(t5["diff"] <= 0.15 and t5["ci"][1] <= 0.20)}
g["describe"] = sh["describe"]
json.dump(g, open(sys.argv[1], "w"), indent=1)
print(g["model"], "n", g["n"], "valid", valid, g["identity"])
for k in ("T0", "T1", "T2", "T3", "T4", "T5"):
    print(k, g[k])
for k, v in sorted(g["describe"].items()):
    print(f"{k:20s} strict {v['strict']:.2f} H {v['H']:.2f} pairing {v['pairing']:.2f}")
