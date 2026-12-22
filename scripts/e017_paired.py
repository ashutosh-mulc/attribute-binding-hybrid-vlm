"""E017: Base minus instruction-tuned, paired by scene (same test scenes 3600-3899), strict accuracy and H.
Logged comparison of the E017 pre-registration; numpy only.

    uv run -q --no-project --with numpy -- python scripts/e017_paired.py <out.json> <base_summary.json> <instruct_summary.json>
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

b, i = (json.load(open(p)) for p in sys.argv[2:4])
assert b["scene_ids"] == i["scene_ids"], "scenes differ"
strict = lambda S: metrics.decisions(np.asarray(S, float))["strict"].astype(float)
H = lambda S: metrics.contrasts(np.asarray(S, float))[0]
g = {"base": b["model"], "instruct": i["model"], "n": len(b["scene_ids"]), "conditions": {}}
for k in b["scores"]:
    row = {}
    for name, f in (("strict", strict), ("H", H)):
        x, y = f(b["scores"][k]), f(i["scores"][k])
        pt, lo, hi = metrics.boot(lambda u, v: np.mean(u - v), x, y)
        row[name] = {"base": float(x.mean()), "instruct": float(y.mean()), "diff": pt, "ci": [lo, hi]}
    g["conditions"][k] = row
json.dump(g, open(sys.argv[1], "w"), indent=1)
for k, r in g["conditions"].items():
    s = r["strict"]
    print(f"{k:34s} base {s['base']:.2f} instruct {s['instruct']:.2f} diff {s['diff']:+.2f} [{s['ci'][0]:+.2f}, {s['ci'][1]:+.2f}]"
          f"   H {r['H']['base']:.2f} vs {r['H']['instruct']:.2f}")
