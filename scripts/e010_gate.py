"""E010 gate G10, computed from the saved scores of the shards of code/qwen/g10.py (CPU, numpy only).

    uv run -q --no-project --with numpy -- python scripts/e010_gate.py <out.json> <g10_summary.json> [<g10_summary.json> ...]

Shards (disjoint dev scene slices) are concatenated. Rules are those of experiments/E010-labels/README.md; the numbers
in them are not edited after a run exists. Strict = H > max(|A|, |B|) per scene; intervals are 95% paired bootstrap
over scenes (5,000 resamples, seed 2027).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

# thresholds (README, Gate tier)
STRICT_USUAL_MIN = 0.70
HOLDS_COST, HOLDS_CI_LO = 0.50, 0.30
RESCUED_COST, RESCUED_CI_HI = 0.20, 0.35


def auc(s):
    p = np.concatenate([s[:, 0, 0], s[:, 1, 1]])
    n = np.concatenate([s[:, 0, 1], s[:, 1, 0]])
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


def describe(S):
    S = np.asarray(S, float)
    H, A, B = metrics.contrasts(S)
    d = metrics.decisions(S)
    ans = (((S[:, 0, 0] > 0).astype(float) + (S[:, 1, 1] > 0) + (S[:, 0, 1] <= 0) + (S[:, 1, 0] <= 0)) / 4)
    return {"n": int(len(S)), "H": float(H.mean()), "pairing": float(d["pairing"].mean()),
            "strict": float(d["strict"].mean()), "answer_acc": float(ans.mean()),
            "yes_rate": float((S > 0).mean()), "auc": auc(S)}


def strict(S, key):
    return metrics.decisions(np.asarray(S[key], float))["strict"].astype(float)


def cost(S, a, b):
    u, r = strict(S, a), strict(S, b)
    pt, lo, hi = metrics.boot(lambda x, y: np.mean(x - y), u, r)
    return {"usual": float(u.mean()), "rewound": float(r.mean()), "cost": pt, "ci": [lo, hi]}


def compute(shards):
    S, REP = {}, {}
    for sh in shards:
        for k, v in sh["scores"].items():
            S.setdefault(k, []).extend(v)
        for k, v in sh.get("replacement_acc", {}).items():
            REP.setdefault(k, []).append((v, len(sh["scene_ids"])))
    g = {"n_scenes": int(sum(len(sh["scene_ids"]) for sh in shards)),
         "valid": bool(all(sh["identity_ok"] and sh["finite"] for sh in shards)),
         "identity_max": {k: max(sh["identity"][k] for sh in shards) for k in shards[0]["identity"]}}
    for w in ("W1", "W2"):
        c = cost(S, f"recall|L|twin|usual|{w}", f"recall|L|twin|rwB|{w}")
        cA = cost(S, f"recall|L|twin|usual|{w}", f"recall|L|twin|rwA|{w}")
        lo, hi = c["ci"]
        c["rwA_cost"], c["rwA_ci"] = cA["cost"], cA["ci"]
        c["readable"] = bool(c["usual"] >= STRICT_USUAL_MIN)
        c["verdict"] = ("holds" if (c["cost"] >= HOLDS_COST and lo >= HOLDS_CI_LO)
                        else "rescued" if (c["cost"] <= RESCUED_COST and hi <= RESCUED_CI_HI) else "partial")
        g[w] = c
    g["reference_U"] = cost(S, "recall|U|twin|usual|W1", "recall|U|twin|rwB|W1")
    g["G10_pass"] = bool(g["valid"] and all(g[w]["readable"] and g[w]["verdict"] == "holds" for w in ("W1", "W2")))
    g["describe"] = {k: describe(v) for k, v in sorted(S.items())}
    g["replacement_acc"] = {k: float(sum(v * n for v, n in vs) / sum(n for _, n in vs)) for k, vs in REP.items()}
    return g


if __name__ == "__main__":
    out, paths = sys.argv[1], sys.argv[2:]
    shards = [json.load(open(p)) for p in paths]
    g = compute(shards)
    json.dump(g, open(out, "w"), indent=1)
    print(f"n scenes {g['n_scenes']}  valid {g['valid']}  identity max {g['identity_max']}")
    r = g["reference_U"]
    print(f"reference (format U, E007 rewind): strict {r['usual']:.3f} -> {r['rewound']:.3f}, cost {r['cost']:.3f} "
          f"[{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]")
    for w in ("W1", "W2"):
        c = g[w]
        print(f"format L, {w}: strict usual {c['usual']:.3f}, rwB {c['rewound']:.3f}; cost rwB {c['cost']:.3f} "
              f"[{c['ci'][0]:.3f}, {c['ci'][1]:.3f}], cost rwA {c['rwA_cost']:.3f} "
              f"[{c['rwA_ci'][0]:.3f}, {c['rwA_ci'][1]:.3f}]; readable {c['readable']}; verdict {c['verdict']}")
    print("G10 pass:", g["G10_pass"])
