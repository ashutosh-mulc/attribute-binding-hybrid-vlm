"""Rules of the S battery (README, section "S battery"). Reads s_summary.json, writes s_rules.json next to it.
  uv run -q --no-project --with numpy python paper_v4_math/experiments/s_rules.py <folder> [<folder> ...]
"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "code", "qwen"))
from metrics import boot, contrasts  # noqa: E402

CONTROLS = ("uni25", "uni50", "uni75", "unim", "lmean")


def tools(d):
    S = {k: np.asarray(v, float) for k, v in d["scores"].items()}
    C = {k: contrasts(v) for k, v in S.items()}
    H = lambda k: C[k][0]  # noqa: E731
    st = lambda k: (C[k][0] > np.maximum(np.abs(C[k][1]), np.abs(C[k][2]))).astype(float)  # noqa: E731

    def acc(k):
        s = S[k]
        return ((s[:, 0, 0] > 0).astype(float) + (s[:, 1, 1] > 0) + (s[:, 0, 1] <= 0) + (s[:, 1, 0] <= 0)) / 4
    return S, H, st, acc


def frac(H, arm, x, idx=slice(None)):
    """Share of the usual-minus-rewound contrast that cell x has."""
    return boot(lambda a, r, u: np.mean(a - r) / np.mean(u - r), H(f"{arm}|{x}")[idx], H(f"{arm}|rw")[idx],
                H(f"{arm}|usual")[idx])


def sens(H, x):
    """Order-word sensitivity per scene: how far "first" / "last" move the answer to the named image."""
    return (H(f"recall|{x}") + H(f"pair|{x}")) / 2


def sens_table(H, names, ref):
    """Sensitivity, bias and the share of the usual sensitivity for every cell; readable if the usual one is above 0."""
    u = sens(H, ref)
    out = {n: {"sens": boot(np.mean, sens(H, n)), "bias": boot(lambda a, b: np.mean(a - b) / 2, H(f"recall|{n}"), H(f"pair|{n}")),
               "both": float(((H(f"recall|{n}") > 0) & (H(f"pair|{n}") > 0)).mean()),
               "ratio": boot(lambda a, b: np.mean(a) / np.mean(b), sens(H, n), u)} for n in names}
    return out, bool(out[ref]["sens"][1] > 0)


def small(r):
    return bool(abs(r[0]) <= 0.10 and r[1] >= -0.15 and r[2] <= 0.15)


def is_repair(rho, cost):
    return bool(rho[0] >= 0.5 and rho[1] >= 0.25 and cost[0] <= 0.10 and cost[2] <= 0.20)


def part(k, v):
    return "keys" if k >= 0.5 and v <= 0.25 else "values" if v >= 0.5 and k <= 0.25 else \
        "either" if min(k, v) >= 0.5 else "both needed" if max(k, v) <= 0.25 else "mixed"


def factorial(d):
    S, H, st, _ = tools(d)
    cells = list(itertools.product((0, 1), repeat=4))
    nm = lambda t: "c_" + "".join(map(str, t))  # noqa: E731
    out = {"mean": {arm: {nm(t): {"H": boot(np.mean, H(f"{arm}|{nm(t)}")), "strict": boot(np.mean, st(f"{arm}|{nm(t)}"))}
                          for t in cells} for arm in ("recall", "pair")}}
    for arm in ("recall", "pair"):
        dv = {}
        for t in cells:
            subs = [u for u in cells if all(a <= b for a, b in zip(u, t))]
            for m, f in (("H", H), ("strict", st)):
                dv[f"{m}|{nm(t)}"] = boot(np.mean, sum((-1) ** (sum(t) - sum(u)) * f(f"{arm}|{nm(u)}") for u in subs))
        out[f"dividend_{arm}"] = dv
    r, full = out["mean"]["recall"], out["mean"]["recall"]["c_1111"]["H"][0]
    noy = max(abs(r[nm(t)]["H"][0]) for t in cells if not t[0])
    out["F1"] = {"max_abs_H_without_y": noy, "limit": 0.25 * full, "pass": bool(noy <= 0.25 * full)}
    tier = [[r[nm(t)]["H"][0] for t in cells if (t[0], t[0] and t[2]) == g] for g in ((0, 0), (1, 0), (1, 1))]
    out["F2"] = {"tiers_H": [[min(x), max(x)] for x in tier],
                 "pass": bool(max(tier[0]) < min(tier[1]) and max(tier[1]) < min(tier[2]))}
    dv = {t: abs(out["dividend_recall"][f"H|{nm(t)}"][0]) for t in cells}
    top = max(dv, key=dv.get)
    out["F3"] = {"largest": nm(top), "share_yz": out["dividend_recall"]["H|c_1010"][0] / full, "pass": top == (1, 0, 1, 0)}
    p = {k: out["mean"]["pair"][k]["strict"][0] for k in ("c_1111", "c_1101", "c_1010", "c_1110", "c_1011")}
    ge, le = p["c_1110"], p["c_1011"]  # p closed, a closed
    out["F4"] = {"strict_pair": p, "readable": bool(p["c_1111"] >= 0.80),
                 "pass": bool(p["c_1111"] >= 0.80 and p["c_1101"] <= 0.20 and p["c_1010"] <= 0.20)}
    out["F5"] = {"p_closed": ge, "a_closed": le, "reading": "attention only" if ge >= 0.6 and le <= 0.3 else
                 "positions only" if le >= 0.6 and ge <= 0.3 else "either" if min(ge, le) >= 0.6 else
                 "both needed" if max(ge, le) <= 0.3 else "partial"}
    tab, ok = sens_table(H, [nm(t) for t in cells], "c_1111")
    noy = {nm(t): tab[nm(t)]["ratio"] for t in cells if not t[0]}
    out["F6"] = {"readable": ok, "ratio_without_y": noy, "pass": bool(ok and all(small(v) for v in noy.values()))}
    out["F7"] = {"ratio_with_y": {nm(t): tab[nm(t)]["ratio"] for t in cells if t[0]}}
    out["mean"]["sensitivity"] = tab
    return out


def localise(d, natural):
    S, H, st, acc = tools(d)
    names = [n for n in d["names"] if n not in ("usual", "rw")]
    out = {"cells": {f"{arm}|{n}": {"H": boot(np.mean, H(f"{arm}|{n}")), "strict": boot(np.mean, st(f"{arm}|{n}")),
                                    "pairing": boot(np.mean, (H(f"{arm}|{n}") > 0).astype(float)),
                                    "acc": boot(np.mean, acc(f"{arm}|{n}"))}
                     for arm in ("recall", "pair", "harm") for n in d["names"] if f"{arm}|{n}" in S},
           "alone": {"H": boot(np.mean, H("alone")), "strict": boot(np.mean, st("alone")),
                     "pairing": boot(np.mean, (H("alone") > 0).astype(float))}}
    gap = boot(lambda u, r: np.mean(u - r), H("recall|usual"), H("recall|rw"))
    pu = float((H("recall|usual") > 0).mean())
    out["readable"] = {"gap_H": gap, "pairing_usual": pu, "strict_usual": float(st("recall|usual").mean()),
                       "pass": bool(gap[1] > 0 and (pu >= 0.65 if natural else st("recall|usual").mean() >= 0.70))}
    f = {n: frac(H, "recall", n) for n in names}
    out["frac_recall"] = f
    pgap = boot(lambda u, r: np.mean(u - r), H("pair|usual"), H("pair|rw"))
    out["pair_gap_H"] = pgap
    out["frac_pair"] = {n: frac(H, "pair", n) for n in names} if pgap[1] > 0 or pgap[2] < 0 else None
    out["L1"] = {"K": f["K"], "S": f["S"], "pass": bool(f["K"][0] >= 0.5 and f["K"][1] >= 0.25 and f["S"][0] <= 0.25)}
    if natural:
        pk = float((H("recall|K") > 0).mean())
        out["L1"]["pairing_K"], out["L1"]["pairing_S"] = pk, float((H("recall|S") > 0).mean())
        out["L1"]["pass"] = bool(out["L1"]["pass"] and pk >= pu - 0.15)
    out["L2"] = {"into_rw": {"keys": f["Kk"], "values": f["Kv"], "reading": part(f["Kk"][0], f["Kv"][0])},
                 "from_usual": {"without_usual_keys": f["uKk"], "without_usual_values": f["uKv"],
                                "reading": part(1 - f["uKk"][0], 1 - f["uKv"][0])}}
    out["Kd_Ki"] = {"delimiters": f["Kd"], "image_tokens": f["Ki"]}
    lay = [n for n in names if n[0] == "L"]
    if lay:
        ev, od = slice(0, None, 2), slice(1, None, 2)
        best = max(lay, key=lambda n: frac(H, "recall", n, ev)[0])
        fo = frac(H, "recall", best, od)
        out["L3"] = {"best_on_even": best, "frac_even": frac(H, "recall", best, ev), "frac_odd": fo,
                     "without_it_odd": frac(H, "recall", "N" + best[1:], od), "localised": bool(fo[0] >= 0.5)}
    tab, ok = sens_table(H, d["names"], "usual")
    out["L6"] = {"readable": ok, "S": tab["S"]["ratio"], "K": tab["K"]["ratio"], "rw": tab["rw"]["ratio"],
                 "keys": tab["Kk"]["ratio"], "values": tab["Kv"]["ratio"], "pass": bool(ok and small(tab["S"]["ratio"])),
                 "reading": part(tab["Kk"]["ratio"][0], tab["Kv"]["ratio"][0]), "ratio": {n: v["ratio"] for n, v in tab.items()}}
    out["cells"]["sensitivity"] = tab
    harm = boot(lambda a, u: np.mean(a - u), H("alone"), H("harm|usual"))
    out["harm"] = {"H": harm, "informative": bool(harm[1] > 0), "strict_alone": float(st("alone").mean()),
                   "strict_usual": float(st("harm|usual").mean())}
    if harm[1] > 0:
        rep = {}
        for n in ("rw", "K", "S", "Kk", "Kv", "uKk", "uKv"):
            rho = boot(lambda x, u, a: np.mean(x - u) / np.mean(a - u), H(f"harm|{n}"), H("harm|usual"), H("alone"))
            cost = boot(lambda u, x: np.mean(u - x), st("recall|usual"), st(f"recall|{n}"))
            rep[n] = {"rho": rho, "cost": cost, "strict_harm": float(st(f"harm|{n}").mean()), "repair": is_repair(rho, cost)}
        out["L4"] = {"rho_S": rep["S"]["rho"], "rho_K": rep["K"]["rho"], "pass": bool(rep["S"]["rho"][0] >= 0.5)}
        out["L5"] = {"cells": rep, "read_time_repairs": [n for n in ("Kk", "Kv", "uKk", "uKv") if rep[n]["repair"]]}
    return out


def repair(d):
    S, H, st, acc = tools(d)
    out = {"alone": {"H": boot(np.mean, H("alone")), "strict": boot(np.mean, st("alone")), "acc": boot(np.mean, acc("alone"))}}
    for w in ("W1", "W3"):
        k = lambda arm, n: f"{arm}|{w}|{n}"  # noqa: E731, B023
        o = {}
        U = {n: st(k("harm", n)) + st(k("recall", n)) for n in d["names"]}
        for n in d["names"]:
            o[n] = {f"{m}_{arm}": boot(np.mean, f(k(arm, n))) for arm in ("harm", "recall", "pair")
                    for m, f in (("H", H), ("strict", st), ("acc", acc))}
            if n != "usual":
                # H(alone) is the W1 pair wording; W3 is compared with it too and its rho is read with that caveat
                o[n]["rho"] = boot(lambda x, u, a: np.mean(x - u) / np.mean(a - u), H(k("harm", n)), H(k("harm", "usual")),
                                   H("alone"))
                o[n]["cost"] = boot(lambda u, x: np.mean(u - x), st(k("recall", "usual")), st(k("recall", n)))
                o[n]["repair"] = is_repair(o[n]["rho"], o[n]["cost"])
        perm = np.mean([U[p] for p in ("permA", "permB", "permC")], 0)
        vs = {c: boot(lambda a, b: np.mean(a - b), U["fit"], U[c]) for c in CONTROLS}
        vs["perm_mean"] = boot(lambda a, b: np.mean(a - b), U["fit"], perm)
        vs["usual"] = boot(lambda a, b: np.mean(a - b), U["fit"], U["usual"])
        gain = boot(lambda a, b: np.mean(a - b), st(k("harm", "fit")), st(k("harm", "usual")))
        out[w] = {"cells": o, "P1_repair": o["fit"]["repair"], "P2_strict_harm_gain": gain, "P2_pass": bool(gain[1] > 0),
                  "P3_fit_minus": vs, "P3_pass": bool(all(vs[c][1] > 0 for c in (*CONTROLS, "perm_mean"))),
                  "P4_control_repairs": [c for c in (*CONTROLS, "permA", "permB", "permC") if o[c]["repair"]],
                  "harm": boot(lambda a, u: np.mean(a - u), H("alone"), H(k("harm", "usual")))}
        out[w]["P4_pass"] = not [c for c in out[w]["P4_control_repairs"] if c in ("uni25", "uni50", "uni75", "unim")]
    return out


def main(folder):
    d = json.load(open(os.path.join(folder, "s_summary.json")))
    ok = bool(d["finite"] and all(v <= d["identity_lim"][k] for k, v in d["identity"].items()))
    f = {"factorial": factorial, "repair": repair, "localise": lambda x: localise(x, False),
         "natural": lambda x: localise(x, True)}[d["mode"]]
    out = {"mode": d["mode"], "model": d["model"], "n": len(d["ids"]), "valid": ok, "identity": d["identity"], **f(d)}
    json.dump(out, open(os.path.join(folder, "s_rules.json"), "w"), indent=1)
    slim = {k: v for k, v in out.items() if k not in ("mean", "cells", "dividend_recall", "dividend_pair")}
    for w in ("W1", "W3"):
        if w in slim:
            slim[w] = {k: v for k, v in slim[w].items() if k != "cells"}
    print(json.dumps(slim, indent=None, default=float))


if __name__ == "__main__":
    for x in sys.argv[1:]:
        main(x)
