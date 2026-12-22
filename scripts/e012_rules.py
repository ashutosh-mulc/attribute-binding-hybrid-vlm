"""E012 rules S0-S6, from the saved scores of code/qwen/g12.py (numpy only; thresholds as pre-registered).

    uv run -q --no-project --with numpy -- python scripts/e012_rules.py <out.json> <g12_summary.json>

Strict = H > max(|A|, |B|) per scene; intervals are 95% paired bootstrap over scenes (5,000 resamples, seed 2027).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

LIMITS = {"float32": (1e-4, 1e-3), "float16": (1e-3, 0.10)}  # (same route, different route)
# Different-route identities. I11_split was listed as same-route when E012 was pre-registered; the human reclassified it
# after the run (2026-12-22, README "Amendment"), because one chunk vs two chunks runs different kernel paths.
CROSS = {"I11_plain", "I11_split"}


def strict(S, key):
    return metrics.decisions(np.asarray(S[key], float))["strict"].astype(float)


def diff(S, a, b):
    u, r = strict(S, a), strict(S, b)
    pt, lo, hi = metrics.boot(lambda x, y: np.mean(x - y), u, r)
    return {"a": float(u.mean()), "b": float(r.mean()), "diff": float(pt), "ci": [float(lo), float(hi)]}


def compute(sh):
    S = sh["scores"]
    same, plain = LIMITS[sh["dtype"]]
    valid = bool(sh["finite"] and all(v <= (plain if k in CROSS else same) for k, v in sh["identity"].items()))
    g = {"model": sh["model"], "n": len(sh["scene_ids"]), "valid": valid, "identity": sh["identity"]}
    r = lambda a, b: diff(S, a, b)
    rw = r("recall|prenominal|usual", "recall|prenominal|rw")
    g["S0_reset_costs"] = {**rw, "pass": bool(rw["a"] >= 0.70 and rw["diff"] >= 0.50 and rw["ci"][0] >= 0.40)}
    sw = r("recall|prenominal|usual", "recall|prenominal|sw_other")
    g["S1_swap_keeps"] = {**sw, "pass": bool(sw["diff"] <= 0.20 and sw["ci"][1] <= 0.25)}
    u = float(strict(S, "pair|prenominal|sw_other_R6").mean())
    g["S2_swap_mask_restores"] = {"strict": u, "pass": bool(u >= 0.80)}
    base = float(strict(S, "pair|prenominal|usual_R6").mean())
    gain = r("pair|prenominal|sw_other_R6", "pair|prenominal|usual_R6")
    g["S3_swap_adds_to_mask"] = {**gain, "mask_alone": base,
                                 "pass": bool(gain["diff"] >= 0.10 and gain["ci"][0] >= 0.05) if base <= 0.85 else None}
    e = r("recall|prenominal|usual", "recall|prenominal|rw_early")
    g["S4_early_carries"] = {**e, "pass": bool(e["diff"] >= 0.50 and e["ci"][0] >= 0.40)}
    o = r("recall|prenominal|usual", "recall|prenominal|rw_rest")
    g["S5_rest_not_needed"] = {**o, "pass": bool(o["diff"] <= 0.20 and o["ci"][1] <= 0.25)}
    p = r("recall|predicative|usual", "recall|predicative|rw")
    q = r("recall|predicative|usual", "recall|predicative|sw_other")
    g["S6_paraphrase"] = {"reset": p, "swap": q,
                          "pass": bool(p["a"] >= 0.70 and p["diff"] >= 0.50 and q["diff"] <= 0.20 and q["ci"][1] <= 0.25)}
    g["describe"] = sh["describe"]
    return g


if __name__ == "__main__":
    out, path = sys.argv[1], sys.argv[2]
    g = compute(json.load(open(path)))
    json.dump(g, open(out, "w"), indent=1)
    print(g["model"], "n", g["n"], "valid", g["valid"], g["identity"])
    for k, v in g.items():
        if k.startswith("S"):
            print(k, json.dumps(v))
