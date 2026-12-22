"""E021 gate G21 (dev) and rules (test), from code/qwen/g21.py outputs. numpy only.

    uv run -q --no-project --with numpy -- python scripts/e021_rules.py <out.json> <g21_*.json> [...]

Measures and the two criteria are E019's: per item, both = both arms answered about the named image (H > 0 in each),
sensitivity = (H_first + H_last) / 2; loses = W1, keeps = W2, against the `usual` condition of the same run. Paired
bootstrap over items, 5,000 resamples, seed 2027. Identity limits: DECISIONS.md D17.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

SAME = {"I21_noop", "I21_parts", "I21_shift0"}
SOURCES = {"image": ("sw_blank", "sw_text", "sw_delim", "sw_naked"), "text": ("sw_image",)}
ANOTHER = {"image": "sw_image", "text": "sw_passage"}


def ci(x):
    return [float(v) for v in metrics.boot(np.mean, x)]


def measures(S, pre, cond):
    f = metrics.contrasts(np.asarray(S[f"{pre}first|{cond}"], float))[0]
    l = metrics.contrasts(np.asarray(S[f"{pre}last|{cond}"], float))[0]
    return ((f > 0) & (l > 0)).astype(float), (f + l) / 2


def block(S, conds, pre, kind):
    m = {c: measures(S, pre, c) for c in conds}
    b0, s0 = m["usual"]
    g = {"conditions": {}}
    for c in conds:
        b, s = m[c]
        g["conditions"][c] = {"both": ci(b), "sens": ci(s),
                              "ratio": [float(v) for v in metrics.boot(lambda x, y: np.mean(x) / np.mean(y), s, s0)]}
    C = g["conditions"]
    g["T0_follows_words"] = bool(C["usual"]["both"][0] >= 0.60 and C["usual"]["sens"][1] > 0)
    loses = lambda c: bool(C[c]["both"][0] <= 0.10 and abs(C[c]["ratio"][0]) <= 0.10 and C[c]["ratio"][1] >= -0.15
                           and C[c]["ratio"][2] <= 0.15)
    keeps = lambda c: bool(C[c]["ratio"][0] >= 0.75 and C[c]["ratio"][1] >= 0.65
                           and C[c]["both"][0] >= C["usual"]["both"][0] - 0.10)
    weak = lambda c: bool(C[c]["ratio"][0] <= 0.25 and C[c]["ratio"][2] <= 0.35)
    source = lambda c: "restores" if keeps(c) else "does not restore" if weak(c) else "partial"
    ok = g["T0_follows_words"]
    g["R0_reset_removes"] = loses("rw") if ok else None
    carrier = None
    if ok and loses("rw"):
        rl, rk, cl, ck = loses("rw_rec"), keeps("rw_rec"), loses("rw_conv"), keeps("rw_conv")
        carrier = ("recurrent" if rl and ck else "convolution" if cl and rk else "either part keeps it" if rk and ck
                   else "both parts needed" if rl and cl else "mixed")
    g["R1_carrier"] = carrier
    kinds = "text" if kind == "text" else "image"
    read = bool(ok and loses("rw"))  # the source and position verdicts say something only if the reset removed it
    g["R1b_another_restores"] = source(ANOTHER[kinds]) if read else None
    g["R2_sources"] = {c: (source(c) if read else None) for c in SOURCES[kinds]}
    if kinds == "image":
        g["R3_positions"] = {c: (source(c) if read else None) for c in ("wide", "rw_wide")}
    return g


def compute(sh):
    same, cross = (1e-4, 1e-3) if sh["dtype"] == "float32" else (1e-3, 0.10)
    valid = bool(sh["finite"] and all(v <= (same if k in SAME else cross) for k, v in sh["identity"].items()))
    g = {"kind": sh["kind"], "model": sh["model"], "split": sh["split"], "n": sh["n"], "valid": valid,
         "identity": sh["identity"]}
    pres = ("long|", "short|") if sh["kind"] == "text" else ("",)
    g["blocks"] = {p.strip("|") or "image": block(sh["scores"], sh["conds"], p, sh["kind"]) for p in pres}
    primary = g["blocks"]["long" if sh["kind"] == "text" else "image"]
    g["c1"] = primary["T0_follows_words"]
    return g


if __name__ == "__main__":
    res = []
    for p in sys.argv[2:]:
        g = compute(json.load(open(p)))
        res.append(g)
        print(f"== {g['kind']} {g['model']} {g['split']} n {g['n']} valid {g['valid']} {g['identity']}")
        for name, b in g["blocks"].items():
            print(f"  [{name}] " + "  ".join(f"{k} {v}" for k, v in b.items() if k != "conditions"))
            for c, v in b["conditions"].items():
                print(f"      {c:11s} both {v['both'][0]:.2f}  sens {v['sens'][0]:6.2f}  ratio {v['ratio'][0]:5.2f} "
                      f"[{v['ratio'][1]:5.2f}, {v['ratio'][2]:5.2f}]")
    if any(g["split"] == "dev" for g in res):
        dev = [g for g in res if g["split"] == "dev"]
        print("G21 per job:", {f"{g['kind']}/{g['model'].split('/')[-1]}": bool(g["valid"] and g["c1"]) for g in dev})
        print("G21 pass:", all(g["valid"] and g["c1"] for g in dev))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
