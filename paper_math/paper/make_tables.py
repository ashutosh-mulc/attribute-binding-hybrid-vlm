"""Write the paper's result tables (tables/*.tex) from the saved summaries; no number in the tables is typed by hand.
  uv run -q --no-project --with numpy python paper_v4_math/paper/make_tables.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP = os.path.join(ROOT, "paper_v4_math", "experiments")
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

T = os.path.join(HERE, "tables")
os.makedirs(T, exist_ok=True)


def num(x, f="{:.2f}"):
    """Format a number for LaTeX text with a true minus sign (a small negative keeps its sign, as in -0.00)."""
    t = f.format(x)
    return "$-$" + t[1:] if t.startswith("-") else t


def ci(b, f="{:.2f}"):
    return num(b[0], f) + " [" + num(b[1], f) + ", " + num(b[2], f) + "]"


def write(name, s):
    open(os.path.join(T, name), "w").write(s)
    print("wrote", name)


def t1():
    p = os.path.join(EXP, "results", "T1", "t1_rules.json")
    if not os.path.exists(p):
        return
    r = json.load(open(p))
    lab = {"null": r"none (\textsc{null})", "open_yst": r"$y$ (inherited state)", "open_att": r"$a$ (image attention)",
           "open_zst": r"$z$ (question state)", "open_pos": r"$p$ (positions)", "rw": r"$a,z,p$ (\textsc{rw})",
           "usual": r"$y,a,z,p$ (\textsc{usual})"}
    rows = []
    for c, l in lab.items():
        rr, pp = r["boot_H"][f"recall|{c}"], r["boot_H"][f"pair|{c}"]
        dr, dp = r["describe"][f"recall|{c}"], r["describe"][f"pair|{c}"]
        rows.append(f"{l} & {ci(rr)} & {dr['strict']:.2f} & {ci(pp)} & {dp['strict']:.2f} \\\\")
    s = ("\\begin{tabular}{lrrrr}\n\\toprule\n& \\multicolumn{2}{c}{recall (``first'')} & "
         "\\multicolumn{2}{c}{pair (``last'')}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
         "open channels & $H$ [95\\% CI] & strict & $H$ [95\\% CI] & strict\\\\\n\\midrule\n" + "\n".join(rows) +
         "\n\\bottomrule\n\\end{tabular}\n")
    write("t1.tex", s)
    m = r["T1.0"]
    write("t1_null.tex", f"{max(m['max_order_asym'].values()):.1e}".replace("e-0", "\\times10^{-") + "}")


def t2():
    p = os.path.join(EXP, "results", "T2", "t2_summary.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    r = d["rules"]
    lab = {"rw": "all (0--23)", "rw_early": "0--7", "rw_mid": "8--15", "rw_late": "16--23", "rw_rest": "8--23"}
    rows = []
    for X, l in lab.items():
        rows.append(f"{l} & {ci(r['rho'][X])} & {ci(r['rho_R6'][X])} & {ci(r['sep_cost'][X])} \\\\")
    s = ("\\begin{tabular}{lrrr}\n\\toprule\nlayers rewound & $\\rho$ (harm removed) & $\\rho$ with question mask & "
         "separation cost \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("t2.tex", s)
    D = d["describe"]
    write("t2_numbers.tex",
          f"\\newcommand{{\\TtwoHarm}}{{{ci(r['harm'])}}}\n\\newcommand{{\\TtwoAlone}}{{{D['alone']['H']:.2f}}}\n"
          f"\\newcommand{{\\TtwoUsual}}{{{D['harm|usual']['H']:.2f}}}\n"
          f"\\newcommand{{\\TtwoRecallUsual}}{{{D['recall|usual']['strict']:.2f}}}\n"
          f"\\newcommand{{\\TtwoRecallEarly}}{{{D['recall|rw_early']['strict']:.2f}}}\n")


def t1b():
    p = os.path.join(EXP, "results", "T1b", "t1b_summary.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    A = d["analysis"]
    order = ["o_none", "o_y", "o_a", "o_z", "o_p", "o_ya", "o_yz", "o_yp", "o_az", "o_ap", "o_zp", "o_yaz", "o_yap",
             "o_yzp", "o_azp", "o_yazp"]
    nm = lambda k: "$\\{" + ",".join(k[2:]) + "\\}$" if k != "o_none" else "$\\emptyset$"  # noqa: E731
    rows = []
    for k in order:
        hr, hp = A["recall"]["H"][k], A["pair"]["H"][k]
        dv = A["recall"]["dividend"].get(k)
        rows.append(f"{nm(k)} & {ci(hr)} & {ci(dv) if dv else 'n/a'} & {ci(hp)} \\\\")
    s = ("\\begin{tabular}{lrrr}\n\\toprule\nopen set $T$ & $H_{\\rm recall}(T)$ & dividend $m(T)$ & "
         "$H_{\\rm pair}(T)$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("t1b.tex", s)
    sh = A["recall"]["shapley"]
    lo = A["recall"]["loo_drop"]
    rows = [f"${c}$ & {ci(sh[c])} & {ci(lo[c])} & {ci(A['pair']['shapley'][c])} \\\\" for c in "yazp"]
    s = ("\\begin{tabular}{lrrr}\n\\toprule\nchannel & Shapley share (recall) & leave-one-out drop (recall) & "
         "Shapley share (pair) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("t1b_shapley.tex", s)


def g_(x):
    """Two significant digits, with scientific notation as LaTeX math for small numbers."""
    t = f"{x:.2g}"
    if "e" in t:
        m, e = t.split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return t


def t3():
    p = os.path.join(EXP, "results", "T3", "t3_summary.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    c, dd = d["T3c"], d["T3d"]
    rows = []
    for l in d["deltanet_layers"]:
        gm = c["gamma_by_layer"][str(l)]
        o = c["offset_by_layer"][str(l)]
        rows.append(f"{l} & {g_(gm[1])} & {o['share_perp_in']:.2f} & {o['surv_span']:.2g} & {o['surv_perp']:.2g} & "
                    f"{dd['sharedness'][str(l)]:.2f} & {dd['erank_scene'][str(l)]:.1f} & {dd['erank_blank'][str(l)]:.1f} \\\\")
    s = ("\\begin{tabular}{rrrrrrrr}\n\\toprule\nlayer & median $\\Gamma$ & $\\perp$ share & "
         "\\shortstack[r]{survival\\\\span} & \\shortstack[r]{survival\\\\$\\perp$} & shared & "
         "\\shortstack[r]{erank\\\\scene} & \\shortstack[r]{erank\\\\blank} \\\\\n\\midrule\n" + "\n".join(rows) +
         "\n\\bottomrule\n\\end{tabular}\n")
    write("t3.tex", s)


def posthoc():
    """Post hoc check of the T1b headline in other metrics, and bias and sensitivity (experiments/posthoc_review.py)."""
    p = os.path.join(EXP, "results", "posthoc", "review_posthoc.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    import itertools
    ch = "yazp"
    key = lambda S: "".join(c for c in ch if c in S) if S else "none"  # noqa: E731
    subs = [frozenset(c) for n in range(5) for c in itertools.combinations(ch, n)]
    rows = []
    for metric, name in (("H", r"logit contrast $H$"), ("strict", "strict accuracy"),
                         ("Hnorm", r"$H/(|H|+|B_{\rm img}|+|B_{\rm cap}|)$"), ("pairing", "pairing above its baseline")):
        M = d["t1b_metrics"]["recall"][metric]["mean"]
        base = M["none"][0]  # nothing open: 0 for H, strict accuracy and normalised H, but 0.30 for pairing
        v = lambda S: M[key(frozenset(S))][0] - base  # noqa: E731
        full = v(ch)
        div_yz = sum((-1) ** (2 - len(R)) * v(R) for R in subs if R <= frozenset("yz"))
        rest = max(abs(v(S)) for S in subs if "y" not in S)
        pct = lambda x: f"{x / full:.0%}".replace("%", "\\%")  # noqa: E731
        rows.append(f"{name} & {num(full)} & {num(v('y'))} ({pct(v('y'))}) & {num(v('yz'))} ({pct(v('yz'))}) & "
                    f"{num(div_yz)} ({pct(div_yz)}) & {num(v('z'))} & {num(rest)} ({pct(rest)}) \\\\")
    s = ("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nmetric (recall arm) & all open & $\\{y\\}$ & $\\{y,z\\}$ & "
         "dividend of $\\{y,z\\}$ & $\\{z\\}$ & largest without $y$ \\\\\n\\midrule\n" + "\n".join(rows) +
         "\n\\bottomrule\n\\end{tabular}\n")
    write("posthoc_metrics.tex", s)
    # Three tiers of the 16 cells by the two recurrent links: y closed (8), y open and z closed (4), y and z open (4).
    tier = lambda S: 0 if "y" not in S else (1 if "z" not in S else 2)  # noqa: E731
    rows = []
    for metric, name in (("H", r"logit contrast $H$"), ("strict", "strict accuracy"),
                         ("Hnorm", r"$H/(|H|+|B_{\rm img}|+|B_{\rm cap}|)$"), ("pairing", "pairing")):
        M = d["t1b_metrics"]["recall"][metric]["mean"]
        rg = [(min(M[key(S)][0] for S in subs if tier(S) == t), max(M[key(S)][0] for S in subs if tier(S) == t))
              for t in (0, 1, 2)]
        sep = rg[0][1] < rg[1][0] and rg[1][1] < rg[2][0]
        cells = " & ".join(f"{num(lo)} to {num(hi)}" for lo, hi in rg)
        rows.append(f"{name} & {cells} & {'yes' if sep else 'NO'} \\\\")
    s = ("\\begin{tabular}{@{}lrrrc@{}}\n\\toprule\nmetric (recall arm) & $y$ closed (8 cells) & $y$ open, $z$ closed (4) & "
         "$y$ and $z$ open (4) & tiers separate \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("posthoc_tiers.tex", s)
    B = d["bias_sensitivity"]
    lab = {"o_yazp": "all open (usual)", "o_yz": r"$\{y,z\}$", "o_y": r"$\{y\}$", "o_azp": r"$\{a,z,p\}$ (\textsc{rw})",
           "o_none": "none"}
    rows = [f"{l} & {ci(B[k]['bias_first'])} & {ci(B[k]['sensitivity'])} \\\\" for k, l in lab.items()]
    s = ("\\begin{tabular}{@{}lrr@{}}\n\\toprule\nopen channels & bias toward the first image & sensitivity \\\\\n\\midrule\n"
         + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("posthoc_bias.tex", s)


def rbattery():
    """R battery on held-out scenes (0.8B and 4B): registered rules, the 16 mediator cells, and post hoc checks."""
    R = {}
    for sz, d in (("0.8B", "R08"), ("4B", "R4")):
        q = os.path.join(EXP, "results", d, "r_rules.json")
        if not os.path.exists(q):
            return
        R[sz] = json.load(open(q))
    P = json.load(open(os.path.join(EXP, "results", "posthoc", "r_posthoc.json")))
    a, b = R["0.8B"], R["4B"]

    def ok(x):
        return "held" if x else "failed"

    def r41(r, w):
        x = r["R4"][w]["R4.1_no_order_without_y"]
        return ok(x["pass"]), f"{x['H_strict']['o_ap'][1]:.2f}"

    def r43(r, w):
        x = r["R4"][w]["R4.3_metric"]
        return ok(x["pass_synergy_in_strict"] and x["pass_metric_gap"]), num(x["strict_yz_minus_y"][0]), f"{x['y_alone_strict_share'][0]:.2f}"

    def r44(r, w):
        x = r["R4"][w]["R4.4_bias"]
        return f"{x['bias'][0]:.2f} and {x['sensitivity'][0]:.2f}"

    def r42(r, w):
        return ok(r["R4"][w]["R4.2_synergy"]["pass"]), f"{r['R4'][w]['R4.2_synergy']['yz_over_usual'][0]:.2f}"

    def r44ok(r, w, sign):
        x = r["R4"][w]["R4.4_bias"]["bias_minus_sensitivity"]
        return sign * x[1] > 0 and sign * x[2] > 0

    rows = []
    add = rows.append
    add(r"R0 & validity: identities exact, all scores finite, and a base effect (strict usual $\ge0.70$, rewound $\le0.20$) & "
        + f"{ok(a['R0_valid'] and a['R0_base']['pass'])} (usual {a['R0_base']['strict_usual']:.2f}, rewound {a['R0_base']['strict_rw']:.2f}) & "
        + f"{ok(b['R0_valid'] and b['R0_base']['pass'])} (usual {b['R0_base']['strict_usual']:.2f}, rewound {b['R0_base']['strict_rw']:.2f}) \\\\")
    r1a, r1b = a["R1_competence"], b["R1_competence"]
    add(r"R1 & closing $z$ is specific to order: a single image keeps $c\ge0.5$ of its contrast and the interval of $c-o$ is above 0 (\emph{general} if $c\le0.25$) & "
        + f"{'failed' if r1a['reading'] == 'general' else 'held'} ({r1a['reading']}, $c={num(r1a['single_image_ratio'][0])}$, $o={num(r1a['order_ratio'][0])}$) & "
        + f"{'failed' if r1b['reading'] != 'specific' else 'held'} ({r1b['reading']}, $c={num(r1b['single_image_ratio'][0])}$, $o={num(r1b['order_ratio'][0])}$) \\\\")
    add(r"R2.1 & donor mirror theorem holds in its own regime (check): $\le10^{-4}$ & "
        + f"{ok(a['R2_donor']['R2.1_pass'])} ({g_(a['R2_donor']['R2.1_mirror_max_abs'])}) & not run \\\\")
    ra, rb = a["R2_donor"], b["R2_donor"]
    add(r"R2.2 & the swap needs $z$: $|H(\text{swap}_z)|\le0.25|H(\text{swap})|$ & "
        + f"{ok(ra['R2.2_pass'])} ({num(ra['H_swap_z'][0] / ra['H_swap'][0])}) & {ok(rb['R2.2_pass'])} ({num(rb['H_swap_z'][0] / rb['H_swap'][0])}) \\\\")
    add(r"R2.3 & no prediction: with $a$ closed the swap keeps $\ge0.5$ of its effect (\emph{direct}) or $\le0.25$ (via the question) & "
        + f"{ra['R2.3_reading']} ({num(ra['swap_a_over_swap'][0])}) & not run \\\\")
    ma, mb = a["R3_mediators"], b["R3_mediators"]
    add(r"R3.1 & the pass-through of the first image's state is not the carrier: $|H(m_{0010})|\le0.25H(\text{usual})$ & "
        + f"{ok(ma['R3.1_pass'])} ({num(ma['T_only'][0])}) & {ok(mb['R3.1_pass'])} ({num(mb['T_only'][0])}) \\\\")
    add(r"R3.2 & the encoding of the second image is: $H(m_{1101})\ge0.5H(\text{usual})$ & "
        + f"{ok(ma['R3.2_pass'])} ({num(ma['encoding_KWC'][0])}) & {ok(mb['R3.2_pass'])} ({num(mb['encoding_KWC'][0])}) \\\\")
    add(r"R3.3 & guess: the attention entries alone suffice, $H(m_{1000})\ge0.5H(\text{usual})$ & "
        + f"{ok(ma['R3.3_guess_K'])} ({num(ma['K_only'][0])}) & {ok(mb['R3.3_guess_K'])} ({num(mb['K_only'][0])}) \\\\")
    add(r"R4.1 & no order without $y$: $|H|\le0.25H(\text{usual})$ and strict $\le0.20$ for \textsc{none}, $z$, $\{a,p\}$ and \textsc{rw}, in wordings W1 / W3 & "
        + f"{r41(a, 'W1')[0]} / {r41(a, 'W3')[0]} (strict accuracy of $\\{{a,p\\}}$ alone {r41(a, 'W1')[1]} / {r41(a, 'W3')[1]}) & "
        + f"{r41(b, 'W1')[0]} / {r41(b, 'W3')[0]} ({r41(b, 'W1')[1]} / {r41(b, 'W3')[1]}) \\\\")
    add(r"R4.2 & synergy in $H$: positive interaction of $y$ and $z$ with $\{a,p\}$ open and closed, and $H(\{y,z\})\ge0.5H(\text{usual})$ & "
        + f"{r42(a, 'W1')[0]} / {r42(a, 'W3')[0]} ($H(\\{{y,z\\}})$ is {r42(a, 'W1')[1]} / {r42(a, 'W3')[1]} of usual) & {r42(b, 'W1')[0]} / {r42(b, 'W3')[0]} ({r42(b, 'W1')[1]} / {r42(b, 'W3')[1]} of usual) \\\\")
    add(r"R4.3 & synergy also in strict accuracy, and a metric gap ($y$ alone gives $\ge0.25$ of usual strict accuracy but $\le0.25$ of usual $H$) & "
        + f"{r43(a, 'W1')[0]} / {r43(a, 'W3')[0]} (strict accuracy gained by opening $z$: {r43(a, 'W1')[1]} / {r43(a, 'W3')[1]}) & "
        + f"{r43(b, 'W1')[0]} / {r43(b, 'W3')[0]} (gain {r43(b, 'W1')[1]} / {r43(b, 'W3')[1]}, and $y$ alone gives {r43(b, 'W1')[2]} / {r43(b, 'W3')[2]} of usual strict accuracy) \\\\")
    add(r"R4.4 & check (W1 was fixed by an earlier run on these scenes): bias exceeds sensitivity at 0.8B and sensitivity exceeds bias at 4B (values: bias and sensitivity) & "
        + f"{ok(r44ok(a, 'W1', 1) and r44ok(a, 'W3', 1))} ({r44(a, 'W1')} / {r44(a, 'W3')}) & {ok(r44ok(b, 'W1', -1) and r44ok(b, 'W3', -1))} ({r44(b, 'W1')} / {r44(b, 'W3')}) \\\\")
    s = ("\\begin{tabular}{@{}lL{2.2in}L{1.55in}L{1.55in}@{}}\n\\toprule\nRule & Prediction and criterion & 0.8B & 4B \\\\\n\\midrule\n"
         + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("r_rules.tex", s)
    # The 16 mediator cells m_KWTC (recall arm, wording W1): 1 = taken from the usual pass, 0 = from the rewound pass.
    rows = []
    for k in range(16):
        bits = f"{k:04b}"
        cells = []
        for r in (a, b):
            t = r["R3_mediators"]["tables"]
            cells.append(f"{ci(t['recall|H']['mean'][bits])} & {t['recall|strict']['mean'][bits][0]:.2f}")
        lab = {"0000": " (rewound)", "1111": " (usual)", "1000": " ($K$ alone)", "0111": " (all but $K$)", "0010": " ($T$ alone)",
               "1101": " (all but $T$)"}.get(bits, "")
        rows.append(f"{' '.join(bits)}{lab} & {cells[0]} & {cells[1]} \\\\")
    sh = [[r["R3_mediators"]["tables"]["recall|H"]["shapley_KWTC"][i] for i in range(4)] for r in (a, b)]
    rows.append("\\midrule")
    for i, nme in enumerate("KWTC"):
        rows.append(f"Shapley share of ${nme}$ & {ci(sh[0][i])} & & {ci(sh[1][i])} & \\\\")
    s = ("\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n$K\\,W\\,T\\,C$ & \\multicolumn{2}{c}{0.8B} & \\multicolumn{2}{c}{4B} \\\\\n"
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n & $H$ [95\\% CI] & strict & $H$ [95\\% CI] & strict \\\\\n\\midrule\n"
         + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("r_cells.tex", s)
    # Post hoc checks on the held-out scenes.
    rows = []
    for sz in ("0.8B", "4B"):
        x = P["R08" if sz == "0.8B" else "R4"]
        rows.append(f"{sz} & {ci(x['order_over_single_z_open'])} & {ci(x['order_over_single_z_closed'])} \\\\")
    s1 = ("\\begin{tabular}{@{}lrr@{}}\n\\toprule\n & $z$ open & $z$ closed \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("r_post_ratio.tex", s1)
    S = P["R4"]["strict"]
    cells = [("usual", "pair|usual"), ("$z$ closed", "pair|o_yap"), ("$a,p$ closed", "pair|o_yz"), ("$K$ alone", "pair|m_1000"),
             ("all but $K$", "pair|m_0111")]
    s2 = ("\\begin{tabular}{@{}lr@{}}\n\\toprule\n4B, question about the last image & strict accuracy \\\\\n\\midrule\n"
          + "\n".join(f"{c} & {ci(S[k])} \\\\" for c, k in cells) + "\n\\bottomrule\n\\end{tabular}\n")
    write("r_post_pair.tex", s2)

    # Three tiers of the eight key cells on held-out scenes (recall arm): y closed, y open with z closed, y and z open.
    tiers = (("none", "o_z", "o_ap", "rw"), ("o_y", "o_yap"), ("o_yz", "usual"))
    rows = []
    for sz, d in (("0.8B", "R08"), ("4B", "R4")):
        D = json.load(open(os.path.join(EXP, "results", d, "r_summary.json")))["describe"]
        for w in ("W1", "W3"):
            for metric, name in (("H", "$H$"), ("strict", "strict accuracy")):
                rg = [(min(D[f"recall|{w}|{c}"][metric] for c in t), max(D[f"recall|{w}|{c}"][metric] for c in t)) for t in tiers]
                sep = rg[0][1] < rg[1][0] and rg[1][1] < rg[2][0]
                rows.append(f"{sz} & {w} & {name} & " + " & ".join(f"{num(lo)} to {num(hi)}" for lo, hi in rg)
                            + f" & {'yes' if sep else 'no'} \\\\")
    s3 = ("\\begin{tabular}{@{}lllrrrc@{}}\n\\toprule\nsize & wording & metric & $y$ closed (4 cells) & $y$ open, $z$ closed (2) & "
          "$y$ and $z$ open (2) & tiers separate \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("r_tiers.tex", s3)

    # Order-word sensitivity (H_recall + H_pair)/2 of each key cell as a share of the usual wiring (post hoc).
    cellsS = [("none", r"\textsc{none}"), ("o_z", r"$\{z\}$"), ("o_ap", r"$\{a,p\}$"), ("rw", r"$\{a,z,p\}$ (\textsc{rw})"),
              ("o_y", r"$\{y\}$"), ("o_yap", r"$\{y,a,p\}$"), ("o_yz", r"$\{y,z\}$"), ("usual", "all open")]
    rows = []
    for sz, d in (("0.8B", "R08"), ("4B", "R4")):
        D = json.load(open(os.path.join(EXP, "results", d, "r_summary.json")))["describe"]
        for w in ("W1", "W3"):
            sens = lambda c: (D[f"recall|{w}|{c}"]["H"] + D[f"pair|{w}|{c}"]["H"]) / 2  # noqa: E731
            rows.append(f"{sz}, {w} & " + " & ".join(num(sens(c) / sens("usual"), "{:.3f}") for c, _ in cellsS) + " \\\\")
    s4 = ("\\begin{tabular}{@{}l" + "r" * len(cellsS) + "@{}}\n\\toprule\nopen channels & " + " & ".join(l for _, l in cellsS)
          + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("r_sens.tex", s4)
    B = P["R4"]["bias_sens"]
    u = B["W1|usual"]["sens"][0]
    iv = lambda c: "[" + num(B[f"W1|{c}"]["sens"][1] / u, "{:.3f}") + ", " + num(B[f"W1|{c}"]["sens"][2] / u, "{:.3f}") + "]"  # noqa: E731
    write("r_sens_ci.tex", "\\newcommand{\\RsensCI}{" + f"At 4B in W1 the 95\\% intervals are {iv('o_ap')} for $\\{{a,p\\}}$, {iv('o_y')} for $\\{{y\\}}$, "
          f"{iv('o_yap')} for $\\{{y,a,p\\}}$ and {iv('o_yz')} for $\\{{y,z\\}}$." + "}\n")


def r5():
    """R5: edits of the second image's inherited state, fitted on development scenes, judged on test scenes (0.8B)."""
    q = os.path.join(EXP, "results", "R5", "r5_summary.json")
    if not os.path.exists(q):
        return
    j = json.load(open(q))
    R, D = j["rules"], j["describe"]
    lab = [("rw", "rewind of every layer"), ("early", "all early layers (0 to 7)")]
    lab += [(f"only{l}", f"layer {l} alone") for l in (0, 1, 2, 4, 5, 6)]
    lab += [(f"early_not{l}", f"early except layer {l}") for l in (0, 1, 2, 4, 5, 6)]
    lab += [("lp25", "first-order direction, 0.25"), ("lp50", "first-order direction, 0.5"),
            ("lp100", "first-order direction, 1"), ("fit", "fitted head-level edit")]
    rows = []
    for k, name in lab:
        r = R[k]
        rows.append(f"{name} & {ci(r['rho'])} & {ci(r['cost'])} & {r['strict_harm']:.2f} & {r['strict_sep']:.2f} & "
                    f"{D['harm|' + k]['answer_acc']:.3f} / {D['sep|' + k]['answer_acc']:.3f} & {'yes' if r['repair'] else 'no'} \\\\")
    u = R["usual"]
    base = (f"usual wiring & & & {u['strict_harm']:.2f} & {u['strict_sep']:.2f} & "
            f"{D['harm|usual']['answer_acc']:.3f} / {D['sep|usual']['answer_acc']:.3f} & \\\\\n"
            f"second image alone & & & {u['strict_alone']:.2f} & & {D['alone']['answer_acc']:.3f} / & \\\\")
    s = ("\\begin{tabular}{@{}lrrrrrc@{}}\n\\toprule\nedit & $\\rho$ [95\\% CI] & cost [95\\% CI] & strict, harm & "
         "strict, recall & answer acc. & repair \\\\\n\\midrule\n" + base + "\n\\midrule\n" + "\n".join(rows) +
         "\n\\bottomrule\n\\end{tabular}\n")
    write("r5_edits.tex", s)
    fo = j["first_order"]
    write("r5_numbers.tex", "\\newcommand{\\RfiveCos}{" + f"{fo['cos']:.2f}" + "}\n")


def stables():
    """S battery (test scenes, n = 100 or 200): null, channel shares, localisation, repair with controls."""
    S = os.path.join(EXP, "results", "S")
    if not os.path.exists(os.path.join(S, "SF08", "s_rules.json")):
        return
    J = lambda j, f="s_rules.json": json.load(open(os.path.join(S, j, f)))  # noqa: E731
    # the exact null in the all-closed configuration
    mx = {}
    for tag, j in (("a", "SF08"), ("b", "SF4")):
        sc = J(j, "s_summary.json")["scores"]
        v = 0.0
        for arm in ("recall", "pair"):
            for q in sc[f"{arm}|c_0000"]:
                v = max(v, abs((q[0][0] - q[0][1] - q[1][0] + q[1][1]) / 2))
        mx[tag] = v
    write("s_numbers.tex", "\\newcommand{\\SnullA}{" + g_(mx["a"]) + "}\n\\newcommand{\\SnullB}{" + f"{mx['b']:.3f}" + "}\n")
    # share of usual sensitivity left after closing one channel (bits y a z p, 1 = open)
    F = {sz: J(j) for sz, j in (("0.8B", "SF08"), ("4B", "SF4"))}
    close = {"$y$": ("c_0111", "without"), "$a$": ("c_1011", "with"), "$z$": ("c_1101", "with"), "$p$": ("c_1110", "with")}
    rows = []
    for lab, (cell, kind) in close.items():
        vals = []
        for sz in ("0.8B", "4B"):
            f = F[sz]["F6"]["ratio_without_y"] if kind == "without" else F[sz]["F7"]["ratio_with_y"]
            vals.append(ci(f[cell]))
        rows.append(f"Close {lab} & {vals[0]} & {vals[1]} \\\\")
    rows.append("\\midrule")
    rows.append("$\\{y,z\\}$ share of $H$ & "
                + " & ".join(f"{F[sz]['F3']['share_yz']:.2f}" for sz in ("0.8B", "4B")) + " \\\\")
    rows.append("$y$ dividend, strict & "
                + " & ".join(f"{F[sz]['dividend_recall']['strict|c_1000'][0]:.2f}" for sz in ("0.8B", "4B")) + " \\\\")
    s1 = ("\\begin{tabular}{@{}lrr@{}}\n\\toprule\n & 0.8B & 4B \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("s_channels.tex", s1)
    # localisation: K alone, states alone, keys alone, values alone, in the contrast (frac) and in sensitivity (sens)
    runs = (("0.8B scenes", "SL08"), ("2B scenes", "SL2"), ("4B scenes", "SL4"), ("0.8B photos", "SN08"), ("4B photos", "SN4"))
    rows = []
    for name, j in runs:
        r = J(j)
        fr, se = r["frac_recall"], r["L6"]
        rows.append(f"{name} & {r['n']} & {ci(fr['K'])} & {ci(fr['S'])} & {ci(fr['Kk'])} & {ci(fr['Kv'])} & {se['K'][0]:.2f} & {se['keys'][0]:.2f} & {se['values'][0]:.2f} \\\\")
    s2 = ("\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n & $n$ & \\multicolumn{4}{c}{share of the first-image contrast restored by} & \\multicolumn{3}{c}{share of the sensitivity returned by}\\\\\n"
          "\\cmidrule(lr){3-6}\\cmidrule(lr){7-9}\n & & $K$ & states & keys alone & values alone & $K$ & keys & values \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("s_local.tex", s2)
    # repair with controls (0.8B, 200 new scenes, wording W1)
    r = J("SR08")["W1"]["cells"]
    lab = [("usual", "no edit"), ("rw", "full rewind"), ("fit", "fitted head-level edit"), ("lp25", "first-order direction, 0.25"),
           ("lp50", "first-order direction, 0.5"), ("uni25", "uniform reset 0.25"), ("uni50", "uniform reset 0.5"),
           ("uni75", "uniform reset 0.75"), ("unim", "uniform reset, fit's mean"), ("lmean", "fit's layer means"),
           ("permA", "head shuffle A"), ("permB", "head shuffle B"), ("permC", "head shuffle C")]
    rows = []
    for k, nm in lab:
        c = r[k]
        rho = ci(c["rho"]) if "rho" in c else ""
        cost = ci(c["cost"]) if "cost" in c else ""
        rep = ("yes" if c["repair"] else "no") if "repair" in c else ""
        rows.append(f"{nm} & {rho} & {cost} & {c['strict_harm'][0]:.2f} & {c['acc_recall'][0]:.2f} & {rep} \\\\")
    s3 = ("\\begin{tabular}{@{}lrrrrc@{}}\n\\toprule\nedit & $\\rho$ [95\\% CI] & cost [95\\% CI] & strict, harm & answer acc., recall & repair \\\\\n\\midrule\n"
          + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("s_repair.tex", s3)


if __name__ == "__main__":
    t1()
    t2()
    t1b()
    t3()
    posthoc()
    rbattery()
    r5()
    stables()
