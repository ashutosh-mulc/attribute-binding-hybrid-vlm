"""E013 gate G13 from the saved scores of code/qwen/g13.py.  usage: e013_gate.py <out.json> <g13_summary.json>"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

sh = json.load(open(sys.argv[2]))
S = sh["scores"]
dec = lambda k, m: metrics.decisions(np.asarray(S[k], float))[m].astype(float)
CROSS = {"I11_plain", "I11_split"}  # different-route identities (DECISIONS.md D17); float32 only here
valid = bool(sh["finite"] and all(v <= (1e-3 if k in CROSS else 1e-4) for k, v in sh["identity"].items()))
u, r = dec("recall|usual", "strict"), dec("recall|rw", "strict")
cost, lo, hi = metrics.boot(lambda a, b: np.mean(a - b), u, r)
g = {"n": len(sh["ids"]), "valid": valid, "identity": sh["identity"],
     "c1": {"pairing": float(dec("alone", "pairing").mean()), "strict": float(dec("alone", "strict").mean())},
     "c2": {"strict": float(u.mean())},
     "c3": {"usual": float(u.mean()), "rw": float(r.mean()), "cost": float(cost), "ci": [float(lo), float(hi)]},
     "describe": sh["describe"]}
g["c1"]["pass"] = bool(g["c1"]["pairing"] >= 0.70 and g["c1"]["strict"] >= 0.35)
g["c2"]["pass"] = bool(g["c2"]["strict"] >= 0.30)
g["c3"]["pass"] = bool(cost >= 0.20 and lo >= 0.08)
g["G13_pass"] = bool(valid and all(g[c]["pass"] for c in ("c1", "c2", "c3")))
json.dump(g, open(sys.argv[1], "w"), indent=1)
print("n", g["n"], "valid", valid, g["identity"])
for c in ("c1", "c2", "c3"):
    print(c, g[c])
print("G13 pass:", g["G13_pass"])
for k, v in sorted(g["describe"].items()):
    print(f"{k:20s} strict {v['strict']:.2f} H {v['H']:.2f} pairing {v['pairing']:.2f} answers {v['answer_acc']:.2f} "
          f"yes {v['yes_rate']:.2f} auc {v['auc']:.2f}")
