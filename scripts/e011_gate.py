"""E011 gate G11, computed from the saved scores of code/qwen/g11.py (numpy only).

    uv run -q --no-project --with numpy -- python scripts/e011_gate.py <out.json> <g11_summary.json>

Rules are those of experiments/E011-neutral-state/README.md; the numbers in them are not edited after a run exists.
Strict = H > max(|A|, |B|) per scene; intervals are 95% paired bootstrap over scenes (5,000 resamples, seed 2027).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

STRICT_USUAL_MIN, PAIR_USUAL_MAX = 0.70, 0.20
RW_COST, RW_CI_LO = 0.50, 0.30
KEPT_COST, KEPT_CI_HI = 0.20, 0.35
LOST_COST, LOST_CI_LO = 0.50, 0.30
REMOVED_GAIN, REMOVED_CI_LO = 0.40, 0.25
NOTREM_GAIN, NOTREM_CI_HI = 0.20, 0.35


def strict(S, key):
    return metrics.decisions(np.asarray(S[key], float))["strict"].astype(float)


def diff(S, a, b):
    """mean(strict(a) - strict(b)) with its paired bootstrap interval."""
    u, r = strict(S, a), strict(S, b)
    pt, lo, hi = metrics.boot(lambda x, y: np.mean(x - y), u, r)
    return {"a": float(u.mean()), "b": float(r.mean()), "diff": float(pt), "ci": [float(lo), float(hi)]}


def separation(d):
    c, (lo, hi) = d["diff"], d["ci"]
    return "kept" if (c <= KEPT_COST and hi <= KEPT_CI_HI) else "lost" if (c >= LOST_COST and lo >= LOST_CI_LO) else "partial"


def leak(d):
    g, (lo, hi) = d["diff"], d["ci"]
    return "removed" if (g >= REMOVED_GAIN and lo >= REMOVED_CI_LO) else \
        "not removed" if (g <= NOTREM_GAIN and hi <= NOTREM_CI_HI) else "partial"


def compute(sh):
    S = sh["scores"]
    g = {"n_scenes": len(sh["scene_ids"]), "identity_max": sh["identity"],
         "valid": bool(sh["identity_ok"] and sh["finite"])}
    rw = diff(S, "recall|prenominal|usual", "recall|prenominal|rw")
    pu = float(strict(S, "pair|prenominal|usual").mean())
    g["c1"] = {"recall_usual": rw["a"], "recall_rw": rw["b"], "cost": rw["diff"], "ci": rw["ci"], "pair_usual": pu,
               "pass": bool(rw["a"] >= STRICT_USUAL_MIN and rw["diff"] >= RW_COST and rw["ci"][0] >= RW_CI_LO
                            and pu <= PAIR_USUAL_MAX)}
    g["G11_pass"] = bool(g["valid"] and g["c1"]["pass"])
    for x in ("blank", "other"):
        sp = diff(S, "recall|prenominal|usual", f"recall|prenominal|sw_{x}")
        lk = diff(S, f"pair|prenominal|sw_{x}", "pair|prenominal|usual")
        g[x] = {"separation_cost": sp, "separation": separation(sp), "leak_gain": lk, "leak": leak(lk)}
    seps = [g[x]["separation"] for x in ("blank", "other")]
    decoupled = any(g[x]["separation"] == "kept" and g[x]["leak"] == "removed" for x in ("blank", "other"))
    g["overall"] = ("decoupled" if decoupled else
                    "marker-only" if all(s == "kept" for s in seps) and
                    not any(g[x]["leak"] == "removed" for x in ("blank", "other")) else
                    "content" if all(s == "lost" for s in seps) else "mixed")
    g["layers"] = {n: {"recall_cost": diff(S, "recall|prenominal|usual", f"recall|prenominal|rw_{n}"),
                       "pair_gain": diff(S, f"pair|prenominal|rw_{n}", "pair|prenominal|usual")} for n in "eml"}
    g["rw_R6_pair"] = diff(S, "pair|prenominal|rw_R6", "pair|prenominal|usual")
    g["paraphrase"] = {}
    for f in ("predicative", "participle"):
        r = diff(S, f"recall|{f}|usual", f"recall|{f}|rw")
        p = float(strict(S, f"pair|{f}|usual").mean())
        g["paraphrase"][f] = {"recall_usual": r["a"], "cost": r["diff"], "ci": r["ci"], "pair_usual": p,
                              "robust": bool(r["a"] >= STRICT_USUAL_MIN and r["diff"] >= RW_COST and r["ci"][0] >= RW_CI_LO
                                             and p <= PAIR_USUAL_MAX),
                              "separation": {x: separation(diff(S, f"recall|{f}|usual", f"recall|{f}|sw_{x}"))
                                             for x in ("blank", "other")},
                              "leak": {x: leak(diff(S, f"pair|{f}|sw_{x}", f"pair|{f}|usual")) for x in ("blank", "other")}}
    g["describe"] = sh["describe"]
    g["replacement_acc"] = sh.get("replacement_acc", {})
    return g


def fmt(d):
    return f"{d['diff']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]"


if __name__ == "__main__":
    out, path = sys.argv[1], sys.argv[2]
    g = compute(json.load(open(path)))
    json.dump(g, open(out, "w"), indent=1)
    c = g["c1"]
    print(f"n scenes {g['n_scenes']}  valid {g['valid']}  identity max {g['identity_max']}")
    print(f"c1: recall strict usual {c['recall_usual']:.3f} -> rw {c['recall_rw']:.3f}, cost {c['cost']:.3f} "
          f"[{c['ci'][0]:.3f}, {c['ci'][1]:.3f}], pair usual {c['pair_usual']:.3f}; pass {c['pass']}")
    print("G11 pass:", g["G11_pass"])
    for x in ("blank", "other"):
        print(f"sw_{x}: separation cost {fmt(g[x]['separation_cost'])} -> {g[x]['separation']}; "
              f"leak gain {fmt(g[x]['leak_gain'])} -> {g[x]['leak']}")
    print("overall:", g["overall"])
    for n in "eml":
        print(f"layers {n}: recall cost {fmt(g['layers'][n]['recall_cost'])}, pair gain {fmt(g['layers'][n]['pair_gain'])}")
    print("rw_R6 pair gain:", fmt(g["rw_R6_pair"]))
    for f, p in g["paraphrase"].items():
        print(f"{f}: recall usual {p['recall_usual']:.3f}, rw cost {p['cost']:.3f} [{p['ci'][0]:.3f}, {p['ci'][1]:.3f}], "
              f"pair usual {p['pair_usual']:.3f}, robust {p['robust']}; separation {p['separation']}, leak {p['leak']}")
