"""Post hoc analyses requested by the early reviews (2026-12-22 evening). Not pre-registered: the reviewer had seen
part of this (strict accuracy of o_y and of usual). Reads only saved scores; no model is run.

  uv run -q --no-project --with numpy python paper_v4_math/experiments/posthoc_review.py

Writes results/posthoc/review_posthoc.json and prints a summary.
1. T1b in other metrics: strict accuracy, pairing, normalised H = H / (|H| + |A| + |B|) per scene; dividends,
   Shapley shares and minimal sufficient sets (same rule as T1b: mean >= 0.5 of all-open, CI lower > 0) per metric.
2. Bias and sensitivity (Routes): per scene, first-image bias = (H_recall - H_pair) / 2 and wording sensitivity =
   (H_recall + H_pair) / 2, for every T1b cell.
3. T3: per-head distribution of the total decay Gamma, and where an inherited offset's surviving energy lies
   (share x survival on the keys' span vs their orthogonal complement), per layer.
"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "code", "qwen"))
from metrics import boot, contrasts  # noqa: E402

R = os.path.join(HERE, "results")
CH = "yazp"


def cell_set(name):
    return frozenset(name[2:]) if name != "o_none" else frozenset()


def per_scene(S, metric):
    H, A, B = contrasts(S)
    if metric == "H":
        return H
    if metric == "strict":
        return (H > np.maximum(np.abs(A), np.abs(B))).astype(float)
    if metric == "pairing":
        return (H > 0).astype(float)
    if metric == "Hnorm":
        return H / np.maximum(np.abs(H) + np.abs(A) + np.abs(B), 1e-12)
    raise ValueError(metric)


def mobius(vals):
    """vals: dict frozenset -> per-scene array. Returns dividends and Shapley shares as per-scene arrays."""
    sets = list(vals)
    div = {}
    for T in sets:
        div[T] = sum(((-1) ** (len(T) - len(S))) * vals[S] for S in sets if S <= T)
    sh = {i: sum(div[T] / len(T) for T in sets if i in T) for i in CH}
    return div, sh


def t1b_metrics():
    e = json.load(open(os.path.join(R, "T1b", "t1b_summary.json")))
    out = {}
    for arm in ("recall", "pair"):
        out[arm] = {}
        for metric in ("H", "strict", "pairing", "Hnorm"):
            vals = {cell_set(c): per_scene(e["scores"][f"{arm}|{c}"], metric) for c in e["switches"]}
            full = frozenset(CH)
            div, sh = mobius(vals)
            mean = {"".join(sorted(T, key=CH.index)) or "none": boot(np.mean, v) for T, v in vals.items()}
            dv = {"".join(sorted(T, key=CH.index)) or "none": boot(np.mean, v) for T, v in div.items()}
            shp = {i: boot(np.mean, v) for i, v in sh.items()}
            allv = float(np.mean(vals[full]) - np.mean(vals[frozenset()]))
            suff = [T for T in vals if np.mean(vals[T]) >= 0.5 * np.mean(vals[full])
                    and boot(np.mean, vals[T])[1] > 0]
            minimal = sorted("".join(sorted(T, key=CH.index)) for T in suff if not any(S < T for S in suff))
            top = max(dv, key=lambda k: abs(dv[k][0]) if k != "none" else -1)
            out[arm][metric] = {"mean": mean, "dividend": dv, "shapley": shp, "effect_all": allv,
                                "minimal_sufficient": minimal, "top_dividend": top,
                                "top_share": dv[top][0] / allv if allv else None,
                                "share_order_ge2": float(sum(dv[k][0] for k in dv if len(k) >= 2 and k != "none")
                                                         / allv) if allv else None}
    # bias / sensitivity
    bs = {}
    for c in e["switches"]:
        hr = per_scene(e["scores"][f"recall|{c}"], "H")
        hp = per_scene(e["scores"][f"pair|{c}"], "H")
        bs[c] = {"bias_first": boot(np.mean, (hr - hp) / 2), "sensitivity": boot(np.mean, (hr + hp) / 2)}
    return out, bs


def t3_heads():
    d = json.load(open(os.path.join(R, "T3", "t3_summary.json")))
    raw = d["T3c"]["raw"]
    g = np.asarray(raw["gamma"])
    lay = np.asarray(raw["layer"])
    res = {}
    ol = np.asarray(raw["off_layer"])
    spi, ssp, spp = (np.asarray(raw[k]) for k in ("share_perp_in", "surv_span", "surv_perp"))
    for l in sorted(set(lay.tolist())):
        gl = g[lay == l]
        sel = ol == l
        e_perp = spi[sel] * spp[sel]
        e_span = (1 - spi[sel]) * ssp[sel]
        res[int(l)] = {"gamma_quantiles_10_50_90": [float(x) for x in np.quantile(gl, [0.1, 0.5, 0.9])],
                       "share_heads_gamma_gt_0.5": float(np.mean(gl > 0.5)),
                       "share_heads_gamma_lt_1e-3": float(np.mean(gl < 1e-3)),
                       "surviving_energy_perp": float(np.mean(e_perp)),
                       "surviving_energy_span": float(np.mean(e_span)),
                       "perp_gt_span_share_items": float(np.mean(e_perp > e_span))}
    return res


def main():
    os.makedirs(os.path.join(R, "posthoc"), exist_ok=True)
    m, bs = t1b_metrics()
    heads = t3_heads()
    json.dump({"t1b_metrics": m, "bias_sensitivity": bs, "t3_heads": heads},
              open(os.path.join(R, "posthoc", "review_posthoc.json"), "w"), indent=1)
    for arm in ("recall",):
        for metric, v in m[arm].items():
            print(f"[{arm} {metric}] all-open effect {v['effect_all']:.3f}; minimal sufficient {v['minimal_sufficient']};"
                  f" top dividend {v['top_dividend']} share {v['top_share']:.2f}; order>=2 share {v['share_order_ge2']:.2f}")
            print("   means  ", {k: round(x[0], 2) for k, x in v["mean"].items()})
            print("   divid. ", {k: round(x[0], 2) for k, x in v["dividend"].items() if abs(x[0]) > 0.02})
            print("   shapley", {k: [round(t, 2) for t in x] for k, x in v["shapley"].items()})
    print("bias/sensitivity (key cells):")
    for c in ("o_yazp", "o_azp", "o_y", "o_yz", "o_yap", "o_none"):
        print(f"   {c:7s} bias {[round(t, 2) for t in bs[c]['bias_first']]} sens {[round(t, 2) for t in bs[c]['sensitivity']]}")
    print("T3 per layer: gamma q10/50/90, share heads >0.5, <1e-3, surviving energy perp vs span")
    for l, v in heads.items():
        q = v["gamma_quantiles_10_50_90"]
        print(f"   L{l:2d} {q[0]:.1e} {q[1]:.1e} {q[2]:.1e}  >0.5 {v['share_heads_gamma_gt_0.5']:.2f}"
              f"  <1e-3 {v['share_heads_gamma_lt_1e-3']:.2f}  perp {v['surviving_energy_perp']:.3f}"
              f" span {v['surviving_energy_span']:.3f}  items perp>span {v['perp_gt_span_share_items']:.2f}")


if __name__ == "__main__":
    main()
