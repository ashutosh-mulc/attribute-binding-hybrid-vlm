"""E020 gate G20 (dev) and rules F0-F7 (test), from code/qwen/g20.py outputs. numpy only.

    uv run -q --no-project --with numpy -- python scripts/e020_rules.py <out.json> <g20_*.json> [...]

Per item, "both" = both slots answered about the named image (H > 0 at both), content accuracy = the target read correctly
at both slots, sensitivity = (H_first + H_second) / 2 (the measures of E019). F1 is E019's W1 and F3 is E019's W2,
applied to these conditions. Paired bootstrap over items, 5,000 resamples, seed 2027. Identity limits: DECISIONS.md D17.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

SAME = {"I20_ids", "I20_assemble"}
PAIRS3 = {"12": ("first", "second"), "13": ("first", "third"), "23": ("second", "third")}


def H(S, k):
    return metrics.contrasts(np.asarray(S[k], float))[0]


def both(S, a, b):
    return ((H(S, a) > 0) & (H(S, b) > 0)).astype(float)


def ci(x):
    return [float(v) for v in metrics.boot(np.mean, x)]


def loss(x, y):
    return [float(v) for v in metrics.boot(lambda a, b: np.mean(a - b), x, y)]


def small(l):
    return bool(l[0] <= 0.10 and l[2] <= 0.15)


def ratio(x, y):
    return [float(v) for v in metrics.boot(lambda a, b: np.mean(a) / np.mean(b), x, y)]


def verdict(l, small_word, large_word):
    return small_word if small(l) else large_word if l[1] >= 0.30 else "partial"


def compute(sh):
    S = sh["scores"]
    same, cross = (1e-4, 1e-3) if sh["dtype"] == "float32" else (1e-3, 0.10)
    valid = bool(sh["finite"] and all(v <= (same if k in SAME else cross) for k, v in sh["identity"].items()))
    ref = {c: both(S, f"ref|U|first|{c}", f"ref|U|second|{c}") for c in sh["conds2"]}
    lab = {c: both(S, f"ref|L|first|{c}", f"ref|L|second|{c}") for c in sh["conds2"]}
    con = {c: both(S, f"content|first|{c}", f"content|second|{c}") for c in sh["conds2"]}
    g = {"model": sh["model"], "data": sh["data"], "split": sh["split"], "n": sh["n"], "n3": sh["n3"], "valid": valid,
         "identity": sh["identity"], "ref": {c: ci(v) for c, v in ref.items()}, "ref_label": {c: ci(v) for c, v in lab.items()},
         "content": {c: ci(v) for c, v in con.items()}}
    g["alone_pairing"] = float(np.mean(H(S, "alone") > 0))
    sens = lambda c: (H(S, f"ref|U|first|{c}") + H(S, f"ref|U|second|{c}")) / 2
    g["sens"] = {c: ci(sens(c)) for c in sh["conds2"]}
    g["sens_ratio"] = {c: ratio(sens(c), sens("full")) for c in sh["conds2"]}
    if sh["split"] == "dev":
        g["c1"] = bool(g["ref"]["full"][0] >= 0.60)
        g["c2"] = bool(g["content"]["full"][0] >= 0.60)
    g["F0_measurable"] = bool(g["ref"]["full"][0] >= 0.60 and g["content"]["full"][0] >= 0.60)
    F0 = g["F0_measurable"]
    g["F1_reference_lost"] = {}
    for c in ("prefix", "empty"):
        r = g["sens_ratio"][c]
        ok = bool(g["ref"][c][0] <= 0.10 and abs(r[0]) <= 0.10 and r[1] >= -0.15 and r[2] <= 0.15)
        g["F1_reference_lost"][c] = {"both": g["ref"][c], "sens_ratio": r, "pass": ok if F0 else None}
    g["F2_content_kept"] = {c: {"loss": loss(con["full"], con[c]), "pass": small(loss(con["full"], con[c])) if F0 else None}
                            for c in ("prefix", "empty")}
    r = g["sens_ratio"]["warm"]
    ok = bool(r[0] >= 0.75 and r[1] >= 0.65 and g["ref"]["warm"][0] >= g["ref"]["full"][0] - 0.10)
    g["F3_one_state_repairs"] = {"both": g["ref"]["warm"], "both_full": g["ref"]["full"], "sens_ratio": r, "pass": ok if F0 else None}
    l = loss(lab["full"], lab["prefix"])
    g["F4_labels"] = {"full": g["ref_label"]["full"], "loss": l,
                      "verdict": verdict(l, "labels repair", "labels do not repair") if g["ref_label"]["full"][0] >= 0.60 else "not measurable"}
    if sh["n3"]:
        r3 = {p: {c: both(S, f"ref3|{p}|{a}|{c}", f"ref3|{p}|{b}|{c}") for c in sh["conds3"]} for p, (a, b) in PAIRS3.items()}
        g["ref3"] = {p: {c: ci(v) for c, v in d.items()} for p, d in r3.items()}
        ok = {p: bool(g["ref3"][p]["full"][0] >= 0.60) for p in PAIRS3}
        g["F0_three"] = ok
        g["F5_one_state_first_vs_later"] = {p: {"loss": loss(r3[p]["full"], r3[p]["warm"]),
                                                "pass": small(loss(r3[p]["full"], r3[p]["warm"])) if ok[p] else None} for p in ("12", "13")}
        l = loss(r3["23"]["full"], r3["23"]["warm"])
        g["F6_one_state_second_vs_third"] = {"loss": l, "verdict": verdict(l, "ordered", "not ordered") if ok["23"] else "not measurable"}
        l = loss(r3["23"]["full"], r3["23"]["count"])
        g["F7_counted_states_second_vs_third"] = {"loss": l, "verdict": verdict(l, "repaired", "not repaired") if ok["23"] else "not measurable"}
    return g


if __name__ == "__main__":
    res = []
    for p in sys.argv[2:]:
        g = compute(json.load(open(p)))
        res.append(g)
        print(f"== {g['model']} {g['data']} {g['split']} n {g['n']} valid {g['valid']} {g['identity']}")
        for k in ("ref", "ref_label", "content"):
            print(f"  {k:10s}", {c: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for c, v in g[k].items()})
        for pr, d in g.get("ref3", {}).items():
            print(f"  ref3 {pr}   ", {c: f"{v[0]:.2f}" for c, v in d.items()})
        for k, v in g.items():
            if k[0] == "F" or k in ("c1", "c2"):
                print("  ", k, json.dumps(v))
    if any(g["split"] == "dev" for g in res):
        print("G20 pass:", bool(all(g["valid"] and g["c1"] and g["c2"] for g in res if g["split"] == "dev")))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
