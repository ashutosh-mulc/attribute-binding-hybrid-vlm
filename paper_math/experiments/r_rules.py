"""Rules of the R battery (README, section "R battery"). Reads r_summary.json, writes r_rules.json next to it.

  uv run -q --no-project --with numpy python paper_v4_math/experiments/r_rules.py <folder with r_summary.json>
"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "code", "qwen"))
from metrics import boot, contrasts  # noqa: E402

MED = [f"m_{k}{w}{t}{c}" for k in (0, 1) for w in (0, 1) for t in (0, 1) for c in (0, 1)]
CONTEXT = {"closed": ("none", "o_y", "o_z", "o_yz"), "open": ("o_ap", "o_yap", "rw", "usual")}  # (0, y, z, yz)


def val(S, metric):
    H, A, B = contrasts(S)
    if metric == "H":
        return H
    if metric == "strict":
        return (H > np.maximum(np.abs(A), np.abs(B))).astype(float)
    return H / np.maximum(np.abs(H) + np.abs(A) + np.abs(B), 1e-12)  # Hnorm


def ratio(x, y):
    return boot(lambda a, b: np.mean(a) / np.mean(b), x, y)


def mobius(v):
    """v: {bit tuple: per-scene values}; dividends and Shapley shares with intervals."""
    n = len(next(iter(v)))
    div = {}
    for T in v:
        div[T] = sum((-1) ** (sum(T) - sum(U)) * v[U] for U in v if all(u <= t for u, t in zip(U, T)))
    sh = [sum(div[T] / sum(T) for T in v if T[i]) for i in range(n)]
    return ({"".join(map(str, T)): boot(np.mean, d) for T, d in div.items()}, [boot(np.mean, s) for s in sh])


def factorial(S, arm, tmpl):
    g = lambda c, m: val(S[f"{arm}|{tmpl}|{c}"], m)  # noqa: E731
    out = {}
    hu = g("usual", "H")
    lim = 0.25 * hu.mean()
    noy = {c: [float(g(c, "H").mean()), float(g(c, "strict").mean())] for c in ("none", "o_z", "o_ap", "rw")}
    out["R4.1_no_order_without_y"] = {"H_strict": noy, "limit_H": float(lim),
                                      "pass": bool(all(abs(h) <= lim and s <= 0.20 for h, s in noy.values()))}
    inter = {}
    for m in ("H", "strict", "Hnorm"):
        for ctx, (o, y, z, yz) in CONTEXT.items():
            inter[f"{m}|{ctx}"] = {"interaction": boot(np.mean, g(yz, m) - g(y, m) - g(z, m) + g(o, m)),
                                   "share": ratio(g(yz, m) - g(y, m) - g(z, m) + g(o, m), g("usual", m)),
                                   "y_alone_share": ratio(g(y, m) - g(o, m), g("usual", m))}
    suff = ratio(g("o_yz", "H"), hu)
    out["R4.2_synergy"] = {"yz_over_usual": suff, "pass": bool(
        all(inter[f"H|{c}"]["interaction"][1] > 0 for c in CONTEXT) and suff[0] >= 0.5
        and boot(np.mean, g("o_yz", "H"))[1] > 0)}
    ds = boot(np.mean, g("o_yz", "strict") - g("o_y", "strict"))
    ss, hs = ratio(g("o_y", "strict"), g("usual", "strict")), ratio(g("o_y", "H"), hu)
    out["R4.3_metric"] = {"strict_yz_minus_y": ds, "y_alone_strict_share": ss, "y_alone_H_share": hs,
                          "pass_synergy_in_strict": bool(ds[1] > 0), "pass_metric_gap": bool(ss[0] >= 0.25 and hs[0] <= 0.25)}
    out["interactions"] = inter
    return out


def main(folder):
    d = json.load(open(os.path.join(folder, "r_summary.json")))
    S = {k: np.asarray(v, float) for k, v in d["scores"].items()}
    H = lambda k: val(S[k], "H")  # noqa: E731
    st = lambda k: val(S[k], "strict")  # noqa: E731
    out = {"model": d["model"], "n": len(d["scene_ids"]), "identity": d["identity"],
           "R0_valid": bool(d["identity_ok"] and d["finite"])}
    u, r = "recall|W1|usual", "recall|W1|rw"
    out["R0_base"] = {"strict_usual": float(st(u).mean()), "strict_rw": float(st(r).mean()),
                      "pass": bool(st(u).mean() >= 0.70 and st(r).mean() <= 0.20)}
    # R1
    c = ratio(H("alone|W1|alone_z"), H("alone|W1|alone"))
    o = ratio(H("recall|W1|o_yap"), H(u))
    gap = boot(lambda a, b, x, y: np.mean(a) / np.mean(b) - np.mean(x) / np.mean(y),
               H("alone|W1|alone_z"), H("alone|W1|alone"), H("recall|W1|o_yap"), H(u))
    out["R1_competence"] = {"single_image_ratio": c, "order_ratio": o, "gap": gap,
                            "strict_alone": float(st("alone|W1|alone").mean()),
                            "strict_alone_z": float(st("alone|W1|alone_z").mean()),
                            "reading": "specific" if c[0] >= 0.5 and gap[1] > 0 else "general" if c[0] <= 0.25 else "partial"}
    # R2
    sw, sz = H("recall|W1|swap"), H("recall|W1|swap_z")
    out["R2_donor"] = {"H_swap": boot(np.mean, sw), "H_swap_z": boot(np.mean, sz),
                       "R2.2_pass": bool(abs(sz.mean()) <= 0.25 * abs(sw.mean()))}
    if "recall|W1|swap_a" in S:
        q = ratio(H("recall|W1|swap_a"), sw)
        out["R2_donor"].update({"R2.1_mirror_max_abs": d["identity"]["I_donor_mirror"],
                                "R2.1_pass": bool(d["identity"]["I_donor_mirror"] <= d["identity_lim"]["I_donor_mirror"]),
                                "swap_a_over_swap": q, "H_swap_full": boot(np.mean, H("recall|W1|swap_full")),
                                "R2.3_reading": "direct" if q[0] >= 0.5 else "via Q" if q[0] <= 0.25 else "partial"})
    # R3
    med = {}
    for arm, m in itertools.product(("recall", "pair"), ("H", "strict", "Hnorm")):
        v = {tuple(int(x) for x in n[2:]): val(S[f"{arm}|W1|{n}"], m) for n in MED}
        dv, sh = mobius(v)
        med[f"{arm}|{m}"] = {"mean": {"".join(map(str, T)): boot(np.mean, x) for T, x in v.items()}, "dividend": dv,
                             "shapley_KWTC": sh}
    t, e = ratio(H("recall|W1|m_0010"), H(u)), ratio(H("recall|W1|m_1101"), H(u))
    k, s = ratio(H("recall|W1|m_1000"), H(u)), ratio(H("recall|W1|m_0111"), H(u))
    out["R3_mediators"] = {"T_only": t, "encoding_KWC": e, "K_only": k, "state_only_WTC": s,
                           "R3.1_pass": bool(abs(t[0]) <= 0.25),
                           "R3.2_pass": bool(e[0] >= 0.5 and boot(np.mean, H("recall|W1|m_1101"))[1] > 0),
                           "R3.3_guess_K": bool(k[0] >= 0.5), "z_M": ratio(H("recall|W1|z_M"), H(u)),
                           "z_C": ratio(H("recall|W1|z_C"), H(u)), "tables": med}
    # R4
    out["R4"] = {}
    for tmpl in ("W1", "W3"):
        if f"recall|{tmpl}|usual" not in S:
            continue
        f = factorial(S, "recall", tmpl)
        hr, hp = H(f"recall|{tmpl}|usual"), H(f"pair|{tmpl}|usual")
        f["R4.4_bias"] = {"bias": boot(np.mean, (hr - hp) / 2), "sensitivity": boot(np.mean, (hr + hp) / 2),
                          "bias_minus_sensitivity": boot(np.mean, -hp),
                          "strict_pair_usual": float(st(f"pair|{tmpl}|usual").mean())}
        f["pair_arm"] = factorial(S, "pair", tmpl)
        out["R4"][tmpl] = f
    json.dump(out, open(os.path.join(folder, "r_rules.json"), "w"), indent=1)
    slim = json.loads(json.dumps(out))
    slim["R3_mediators"].pop("tables")
    for f in slim["R4"].values():
        f.pop("pair_arm"), f.pop("interactions")
    print(json.dumps(slim, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
