"""E015 gate G15 and the order verdict, from the saved scores of code/qwen/g15.py (CPU, numpy only).

    uv run -q --no-project --with numpy -- python scripts/e015_gate.py <out.json> <g15_summary.json> [...]

Rules are those of experiments/E015-order-swap/README.md; their numbers are not edited after a run exists.
H per scene from the recall quadruple (rows = the FIRST image in {A, B}); H > 0 = the answer follows the first image
by position, H < 0 = it follows the second. Intervals: 95% bootstrap over scenes (5,000 resamples, seed 2027).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics  # noqa: E402
from e010_gate import describe  # noqa: E402

USUAL_STRICT_MIN, RW_STRICT_MAX = 0.70, 0.20
PAIRING_STATE_MAX, PAIRING_POSITION_MIN = 0.30, 0.70


def order_verdict(S):
    H, _, _ = metrics.contrasts(np.asarray(S, float))
    h, lo, hi = metrics.boot(np.mean, H)
    pairing = float((H > 0).mean())
    v = ("state" if (hi < 0 and pairing <= PAIRING_STATE_MAX)
         else "position" if (lo > 0 and pairing >= PAIRING_POSITION_MIN) else "neither")
    return {"H": [h, lo, hi], "pairing": pairing, "verdict": v}


def compute(shards):
    S = {}
    for sh in shards:
        for k, v in sh["scores"].items():
            S.setdefault(k, []).extend(v)
    d = {k: describe(v) for k, v in sorted(S.items())}
    g = {"n_scenes": int(sum(len(sh["scene_ids"]) for sh in shards)),
         "valid": bool(all(sh["identity_ok"] and sh["finite"] for sh in shards)),
         "identity_max": {k: max(sh["identity"][k] for sh in shards) for k in shards[0]["identity"]}}
    u, r = d["recall|U|twin|usual|W1"]["strict"], d["recall|U|twin|rw|W1"]["strict"]
    g["c1"] = {"usual_strict": u, "rw_strict": r, "pass": bool(u >= USUAL_STRICT_MIN and r <= RW_STRICT_MAX)}
    g["primary"] = order_verdict(S["recall|U|twin|swap|W1"])  # decides the reading, not the gate
    g["logged"] = {k: order_verdict(S[k]) for k in sorted(S)
                   if k.startswith("recall") and ("|swap|" in k or "|markP|" in k) and k != "recall|U|twin|swap|W1"}
    g["G15_pass"] = bool(g["valid"] and g["c1"]["pass"])
    g["describe"] = d
    return g


if __name__ == "__main__":
    out, paths = sys.argv[1], sys.argv[2:]
    g = compute([json.load(open(p)) for p in paths])
    json.dump(g, open(out, "w"), indent=1)
    print(f"n {g['n_scenes']}  valid {g['valid']}  c1 {g['c1']}")
    p = g["primary"]
    print(f"PRIMARY recall U swap W1: H {p['H'][0]:.2f} [{p['H'][1]:.2f}, {p['H'][2]:.2f}], pairing {p['pairing']:.2f}"
          f" -> {p['verdict']}")
    for k, v in g["logged"].items():
        print(f"  {k}: H {v['H'][0]:.2f} [{v['H'][1]:.2f}, {v['H'][2]:.2f}], pairing {v['pairing']:.2f} -> {v['verdict']}")
    print("G15 pass:", g["G15_pass"])
