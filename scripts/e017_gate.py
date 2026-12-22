"""E017 gate G17 from a code/qwen/g12.py dev summary (Base model).  usage: e017_gate.py <out.json> <g12_summary.json>"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import e012_rules  # noqa: E402

sh = json.load(open(sys.argv[2]))
g = e012_rules.compute(sh)
g["c1"] = bool(g["S0_reset_costs"]["a"] >= 0.60)
g["G17_pass"] = bool(g["valid"] and g["c1"])
json.dump(g, open(sys.argv[1], "w"), indent=1)
print(g["model"], "n", g["n"], "valid", g["valid"], g["identity"])
print("c1 recall usual strict", round(g["S0_reset_costs"]["a"], 3), g["c1"], "| G17 pass:", g["G17_pass"])
for k, v in g.items():
    if k.startswith("S"):
        print(k, json.dumps(v))
