"""E019 rules W0-W2: wording sensitivity from both arms (experiments/E019-ordinal-words). numpy only.

    uv run -q --no-project --with numpy -- python scripts/e019_rules.py <out.json> <name>=<summary.json> [...]
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402


def measures(S, cond, pre=""):
    f = metrics.contrasts(np.asarray(S[f"recall|{pre}{cond}"], float))[0]
    l = metrics.contrasts(np.asarray(S[f"pair|{pre}{cond}"], float))[0]
    return f, l


def compute(sh):
    S = sh["scores"]
    pre = "prenominal|" if any("|prenominal|" in k for k in S) else ""
    out, raw = {}, {}
    for c in ("usual", "rw", "sw_other", "sw_blank", "rw_early", "rw_rest"):
        if f"recall|{pre}{c}" not in S or f"pair|{pre}{c}" not in S:
            continue
        f, l = measures(S, c, pre)
        raw[c] = (f, l)
        mean = lambda x: [float(v) for v in metrics.boot(np.mean, x)]
        out[c] = {"sens": mean((f + l) / 2), "bias": mean((f - l) / 2), "both": mean(((f > 0) & (l > 0)).astype(float)),
                  "first": float(np.mean(f > 0)), "last": float(np.mean(l > 0))}
        fu, lu = raw["usual"]
        out[c]["ratio"] = [float(v) for v in metrics.boot(lambda a, b, u, v: np.mean(a + b) / np.mean(u + v), f, l, fu, lu)]
    u, r, o = out["usual"], out["rw"], out["sw_other"]
    W0 = bool(u["both"][0] >= 0.60 and u["sens"][1] > 0)
    W1 = bool(r["both"][0] <= 0.10 and abs(r["ratio"][0]) <= 0.10 and r["ratio"][1] >= -0.15 and r["ratio"][2] <= 0.15)
    W2 = bool(o["ratio"][0] >= 0.75 and o["ratio"][1] >= 0.65 and o["both"][0] >= u["both"][0] - 0.10)
    return {"model": sh["model"], "n": len(raw["usual"][0]), "conditions": out,
            "W0": W0, "W1": W1 if W0 else None, "W2": W2 if W0 else None}


if __name__ == "__main__":
    g = {}
    for a in sys.argv[2:]:
        name, p = a.split("=", 1)
        g[name] = compute(json.load(open(p)))
        print("==", name, g[name]["model"], "n", g[name]["n"], "W0", g[name]["W0"], "W1", g[name]["W1"], "W2", g[name]["W2"])
        for c, v in g[name]["conditions"].items():
            print(f"  {c:9s} both {v['both'][0]:.2f} sens {v['sens'][0]:6.2f} [{v['sens'][1]:.2f}, {v['sens'][2]:.2f}] "
                  f"ratio {v['ratio'][0]:+.2f} [{v['ratio'][1]:+.2f}, {v['ratio'][2]:+.2f}] first-bias {v['bias'][0]:.2f}")
    json.dump(g, open(sys.argv[1], "w"), indent=1)
