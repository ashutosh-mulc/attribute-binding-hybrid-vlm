"""E009 decision rules N1-N5 from a g7_summary.json (experiments/E009-separates/README.md).

  uv run -q --no-project --with numpy --with pillow -- python scripts/e009_rules.py <g7_summary.json>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code", "qwen"))
import metrics  # noqa: E402


def rules(r):
    def dec(cond, key):
        return metrics.decisions(np.array(r["scores"][cond]))[key].astype(float)

    strict = lambda c: dec(c, "strict")  # noqa: E731
    diff = lambda a, b: metrics.boot(lambda u, v: np.mean(u - v), a, b)  # noqa: E731
    out = {"model": r["model"], "n": len(r["scene_ids"]), "valid": bool(r["valid"])}

    d1 = diff(strict("T4_twin"), strict("T4_twin_rw"))
    out["N1"] = {"base": float(strict("T4_twin").mean()), "drop": d1,
                 "pass": bool(strict("T4_twin").mean() >= 0.70 and d1[0] >= 0.50 and d1[1] >= 0.40)}
    d2 = diff(strict("T3_twin_R1R6"), strict("T3_twin_R1"))
    out["N2"] = {"restored": float(strict("T3_twin_R1R6").mean()), "gain": d2,
                 "pass": bool(strict("T3_twin_R1R6").mean() >= 0.80 and d2[0] >= 0.40 and d2[1] >= 0.30)}
    d3 = diff(strict("T4_twin") - strict("T4_twin_rw"), strict("T4_other") - strict("T4_other_rw"))
    out["N3"] = {"extra_drop": d3, "pass": bool(d3[0] >= 0.40 and d3[1] >= 0.30)}
    base = float(strict("T3_twin").mean())
    if base >= 0.70:
        d4 = diff(strict("T3_twin"), strict("T3_twin_R1"))
        out["N4"] = {"base": base, "drop": d4, "pass": bool(d4[0] >= 0.30 and d4[1] >= 0.20)}
    else:
        out["N4"] = {"base": base, "pass": None}  # not applicable
    if "0.8B" in r["model"]:
        last = metrics.boot(np.mean, dec("T3_twin", "pairing"))
        first = metrics.boot(np.mean, dec("T4_twin", "pairing"))
        out["N5"] = {"pairing_last": last, "pairing_first": first,
                     "pass": bool(last[2] <= 0.20 and first[1] >= 0.80)}
    return out


if __name__ == "__main__":
    print(json.dumps(rules(json.load(open(sys.argv[1]))), indent=1))
