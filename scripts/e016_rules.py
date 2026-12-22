"""E016 gate G16 (dev) and rules N0-N4 (test), from code/qwen/g16.py summaries.

    uv run -q --no-project --with numpy -- python scripts/e016_rules.py <out.json> <g16_summary.json>

pairing = H > 0, strict = H > max(|A|, |B|); 95% paired bootstrap over items. Identity limits: DECISIONS.md D17.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

CROSS = {"I11_plain", "I11_split"}
sh = json.load(open(sys.argv[2]))
S = sh["scores"]
same, cross = (1e-4, 1e-3) if sh["dtype"] == "float32" else (1e-3, 0.10)
valid = bool(sh["finite"] and all(v <= (cross if k in CROSS else same) for k, v in sh["identity"].items()))
dec = lambda k, m="pairing": metrics.decisions(np.asarray(S[k], float))[m].astype(float)


def diff(a, b, m="pairing"):
    u, r = dec(a, m), dec(b, m)
    pt, lo, hi = metrics.boot(lambda x, y: np.mean(x - y), u, r)
    return {"a": float(u.mean()), "b": float(r.mean()), "diff": float(pt), "ci": [float(lo), float(hi)]}


def verdict(d, yes=0.10, no=0.10):
    return "costs" if d["ci"][0] >= yes else "no cost" if d["ci"][1] <= no else "inconclusive"


g = {"model": sh["model"], "split": sh["split"], "n": len(sh["ids"]), "valid": valid, "identity": sh["identity"]}
g["alone"] = {"pairing": float(dec("alone").mean()), "strict": float(dec("alone", "strict").mean())}
g["recall_usual"] = {"pairing": float(dec("recall|usual").mean()), "strict": float(dec("recall|usual", "strict").mean())}
g["reset"] = diff("recall|usual", "recall|rw")
g["reset_strict"] = diff("recall|usual", "recall|rw", "strict")
g["swap"] = diff("recall|usual", "recall|sw_other")
g["harm"] = diff("alone", "harm|usual")
g["capture"] = {"pair_usual": float(dec("pair|usual").mean()), "pair_usual_R6": float(dec("pair|usual_R6").mean())}
if sh["split"] == "dev":
    g["c1"] = bool(g["alone"]["pairing"] >= 0.70)
    g["c2"] = bool(g["recall_usual"]["pairing"] >= 0.65)
    g["G16_pass"] = bool(valid and g["c1"] and g["c2"])
else:
    g["N0_readable"] = bool(g["alone"]["pairing"] >= 0.70)
    g["N1_reset"] = verdict(g["reset"])
    g["N2_swap_keeps"] = bool(g["swap"]["diff"] <= 0.10 and g["swap"]["ci"][1] <= 0.15) if g["N1_reset"] == "costs" else None
    g["N3_harm"] = verdict(g["harm"])
    g["N4_capture"] = bool(g["capture"]["pair_usual"] <= g["alone"]["pairing"] - 0.15)
g["describe"] = sh["describe"]
json.dump(g, open(sys.argv[1], "w"), indent=1)
for k, v in g.items():
    if k != "describe":
        print(k, v)
for k, v in sorted(g["describe"].items()):
    print(f"{k:20s} pairing {v['pairing']:.2f} strict {v['strict']:.2f} H {v['H']:.2f} answers {v['answer_acc']:.2f} yes {v['yes_rate']:.2f}")
