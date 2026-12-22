"""E018 rules (experiments/E018-order-swap-test/README.md), from the saved scores of code/qwen/g15.py (CPU, numpy only).

    uv run -q --no-project --with numpy -- python scripts/e018_rules.py <out.json> <g15_summary.json> [<g12_summary.json>]

One model per call; each model is decided separately. The thresholds are those of the README and are not edited after a
run exists. The optional E012 summary of the same model and scenes is used only for a logged cross-check.

Which image an answer follows, from per-scene H of a quadruple (rows = the asked-about image in {A, B}):
  asked  95% bootstrap CI of mean H above 0 and pairing (share of H > 0) >= 0.70
  other  CI below 0 and pairing <= 0.30
  neither otherwise
recall asks about the first image P, pair about the last image Q, so recall asked = P and pair asked = Q.
Validity (D17, DECISIONS.md): same-route identity I10_noop <= 1e-4 float32 / 1e-3 float16; different-route identities
I10_split, I10_plain, I15_c0split <= 1e-3 / 0.10; every score finite.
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
from e015_gate import PAIRING_POSITION_MIN, PAIRING_STATE_MAX, RW_STRICT_MAX, USUAL_STRICT_MIN  # noqa: E402

ROUTE = {"I10_noop": "same", "I10_split": "different", "I10_plain": "different", "I15_c0split": "different"}
LIMIT = {"float32": {"same": 1e-4, "different": 1e-3}, "float16": {"same": 1e-3, "different": 0.10}}
PAIR_WORDING_MIN = 0.70  # the pair arm can show what "last" refers to only if the model follows it normally
READING = {("Q", "P"): "reference", ("Q", "Q"): "default", ("P", "Q"): "position", ("P", "P"): "marked-default"}


def side(S, arm):
    H, _, _ = metrics.contrasts(np.asarray(S, float))
    h, lo, hi = metrics.boot(np.mean, H)
    pairing = float((H > 0).mean())
    v = ("asked" if (lo > 0 and pairing >= PAIRING_POSITION_MIN)
         else "other" if (hi < 0 and pairing <= PAIRING_STATE_MAX) else "neither")
    img = {"asked": {"recall": "P", "pair": "Q"}[arm], "other": {"recall": "Q", "pair": "P"}[arm], "neither": None}[v]
    return {"H": [h, lo, hi], "pairing": pairing, "side": v, "image": img}


def reading(S, fmt, w, var="swap"):
    r = side(S[f"recall|{fmt}|twin|{var}|{w}"], "recall")
    p = side(S[f"pair|{fmt}|twin|{var}|{w}"], "pair")
    # the reading names apply to swap only (Q is the unmarked image); other variants report the two images
    rd = READING.get((r["image"], p["image"]), "mixed") if var == "swap" else f"recall {r['image']}, pair {p['image']}"
    return {"recall": r, "pair": p, "reading": rd}


def validity(sh):
    lim = LIMIT[sh["dtype"]]
    rows = {}
    for k, v in sh["identity"].items():
        b = k[:-2] if k[-2:] in ("_U", "_L") else k
        rows[k] = {"value": v, "route": ROUTE[b], "limit": lim[ROUTE[b]], "ok": bool(v <= lim[ROUTE[b]])}
    return {"identities": rows, "finite": bool(sh["finite"]),
            "valid": bool(sh["finite"] and len(rows) and all(r["ok"] for r in rows.values()))}


def cross_check(S, g12, ids):
    """Logged only: E012 computed usual and rw on the same scenes with g12.py (prenominal caption, wording T4)."""
    if g12 is None:
        return None
    if g12["scene_ids"][:len(ids)] != ids:
        return {"note": "scene ids differ; not compared"}
    out = {}
    for ours, theirs in (("recall|U|twin|usual|W1", "recall|prenominal|usual"), ("recall|U|twin|rw|W1", "recall|prenominal|rw")):
        if theirs in g12.get("scores", {}):
            a, b = np.asarray(S[ours], float), np.asarray(g12["scores"][theirs], float)[:len(ids)]
            out[ours] = {"max_abs_diff": float(np.abs(a - b).max()), "shape": list(a.shape) == list(b.shape)}
    return out


def compute(sh, g12=None):
    S = sh["scores"]
    d = {k: describe(v) for k, v in sorted(S.items())}
    g = {"model": sh["model"], "dtype": sh["dtype"], "n_scenes": len(sh["scene_ids"]), **validity(sh)}
    u, r = d["recall|U|twin|usual|W1"]["strict"], d["recall|U|twin|rw|W1"]["strict"]
    g["O0"] = {"usual_strict": u, "rw_strict": r, "pass": bool(u >= USUAL_STRICT_MIN and r <= RW_STRICT_MAX)}
    g["O1"] = side(S["recall|U|twin|swap|W1"], "recall")  # primary
    g["O2"] = side(S["pair|U|twin|swap|W1"], "pair")
    pu = d["pair|U|twin|usual|W1"]["strict"]
    g["pair_follows_wording"] = {"usual_strict": pu, "yes": bool(pu >= PAIR_WORDING_MIN)}
    g["reading"] = READING.get((g["O1"]["image"], g["O2"]["image"]), "mixed")
    g["logged"] = {f"{fmt}|{w}|{var}": reading(S, fmt, w, var) for fmt, wds in (("U", ("W1",)), ("L", ("W1", "W2")))
                   for w in wds for var in ("swap", "markP", "rw", "usual") if not (fmt == "U" and var == "swap")}
    g["logged_R6"] = {k: side(v, "pair") for k, v in sorted(S.items()) if k.startswith("pair") and k.endswith(("_R6|W1", "_R6|W2"))}
    g["cross_check_E012"] = cross_check(S, g12, sh["scene_ids"])
    g["describe"] = d
    return g


if __name__ == "__main__":
    out, path = sys.argv[1], sys.argv[2]
    g12 = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
    g = compute(json.load(open(path)), g12)
    json.dump(g, open(out, "w"), indent=1)
    print(f"{g['model']} {g['dtype']} n {g['n_scenes']}  valid {g['valid']}  O0 {g['O0']}")
    for k in ("O1", "O2"):
        v = g[k]
        print(f"{k}: H {v['H'][0]:.2f} [{v['H'][1]:.2f}, {v['H'][2]:.2f}], pairing {v['pairing']:.2f} -> {v['side']}"
              f" (follows {v['image']})")
    print("pair follows wording:", g["pair_follows_wording"], " READING:", g["reading"])
    for k, v in g["logged"].items():
        print(f"  {k}: recall -> {v['recall']['image']}, pair -> {v['pair']['image']}: {v['reading']}")
    print("cross-check E012:", g["cross_check_E012"])
