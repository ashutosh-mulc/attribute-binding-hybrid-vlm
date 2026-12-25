"""E025 gate G25 (dev) and rules (test), from code/qwen/g25.py outputs. numpy only.

    uv run -q --no-project --with numpy -- python scripts/e025_rules.py <out.json> <g25_summary.json> [...]

Per scene, pairing = H > 0 (code/qwen/metrics.py). Chance is 0.5. For a condition v,
q(v) = (pairing(v) - 0.5) / (pairing(usual) - 0.5): the share of the above-chance pairing of normal reading that v has.
A change that only wrecks Q's memory gives pairing near 0.5 and q near 0. The registration is
experiments/E025-tag-vector/README.md. Identity limits: DECISIONS.md D17.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

LIMITS = {"I25_zero": (1e-4, 1e-3), "I25_true": (1e-3, 0.10), "I25_unrot": (1e-4, 0.02), "I25_plain": (1e-3, 0.10)}


def pairing(sh, arm, v):
    return metrics.decisions(np.asarray(sh["scores"][f"{arm}|{v}"], float))["pairing"].astype(float)


def q(u, x):
    return metrics.boot(lambda a, b: (b.mean() - 0.5) / (a.mean() - 0.5), u, x)


def compute(sh):
    col = 0 if sh["dtype"] == "float32" else 1
    valid = bool(sh["finite"] and set(sh["identity"]) == set(LIMITS)
                 and all(sh["identity"][k] <= LIMITS[k][col] for k in LIMITS))
    names = sorted({k.split("|")[1] for k in sh["scores"]})
    g = {"model": sh["model"], "split": sh["split"], "n": len(sh["scene_ids"]), "valid": valid, "identity": sh["identity"],
         "pairing": {arm: {v: float(pairing(sh, arm, v).mean()) for v in names} for arm in ("recall", "pair")}}
    u = pairing(sh, "recall", "usual")
    g["readable"] = bool(u.mean() >= 0.80)
    if not g["readable"]:
        return g
    g["q"] = {v: list(q(u, pairing(sh, "recall", v))) for v in names}
    g["reset_cost"] = list(metrics.boot(lambda a, b: a.mean() - b.mean(), u, pairing(sh, "recall", "rw")))
    g["gate_costs"] = bool(g["reset_cost"][0] >= 0.20)
    g["gate_patch"] = bool(g["q"]["patch"][0] >= 0.70)
    g["T1_tag"] = bool(g["q"]["tag"][0] >= 0.50 and g["q"]["tag"][1] >= 0.40)
    g["T2_random"] = bool(g["q"]["rand"][0] <= 0.10)
    g["T3_swap"] = bool(g["pairing"]["recall"]["swap"] <= 0.25)
    if not (valid and g["gate_costs"] and g["gate_patch"]):
        g["reading"] = "not readable"
    elif not g["T2_random"]:
        g["reading"] = "not interpretable: the random control also restores"
    elif g["T1_tag"]:
        g["reading"] = "one shared vector restores at least half"
    elif g["q"]["tag_pos"][0] >= 0.50:
        g["reading"] = "a content-independent change restores, but not as one shared vector"
    else:
        g["reading"] = "no fixed added change restores half"
    return g


if __name__ == "__main__":
    res = []
    for p in sys.argv[2:]:
        g = compute(json.load(open(p)))
        res.append(g)
        print(f"== {g['model']} {g['split']} n {g['n']} valid {g['valid']} {g['identity']}")
        if not g["readable"]:
            print("  not readable: usual pairing", g["pairing"]["recall"]["usual"])
            continue
        for v, x in g["q"].items():
            print(f"  {v:8s} pairing first {g['pairing']['recall'][v]:.3f} last {g['pairing']['pair'][v]:.3f}  "
                  f"q {x[0]:6.2f} [{x[1]:6.2f}, {x[2]:6.2f}]")
        print(f"  reset cost {g['reset_cost'][0]:.3f}  ->  {g['reading']}; swap flips: {g['T3_swap']}")
        if g["split"] == "dev":
            print("  G25 pass:", bool(g["valid"] and g["gate_costs"] and g["gate_patch"]))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
