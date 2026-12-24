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


def ci(b, f="{:.2f}"):
    return (f + " [" + f + ", " + f + "]").format(*b)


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
    s = ("\\begin{tabular}{lrrr}\n\\toprule\nlayers rewound & $\\rho$ (harm removed) & $\\rho$ with R6 & "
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
        rows.append(f"{nm(k)} & {ci(hr)} & {ci(dv) if dv else '--'} & {ci(hp)} \\\\")
    s = ("\\begin{tabular}{lrrr}\n\\toprule\nopen set $T$ & $H_{\\rm recall}(T)$ & dividend $m(T)$ & "
         "$H_{\\rm pair}(T)$ \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("t1b.tex", s)
    sh = A["recall"]["shapley"]
    lo = A["recall"]["loo_drop"]
    rows = [f"${c}$ & {ci(sh[c])} & {ci(lo[c])} & {ci(A['pair']['shapley'][c])} \\\\" for c in "yazp"]
    s = ("\\begin{tabular}{lrrr}\n\\toprule\nchannel & Shapley share (recall) & leave-one-out drop (recall) & "
         "Shapley share (pair) \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("t1b_shapley.tex", s)


def t3():
    p = os.path.join(EXP, "results", "T3", "t3_summary.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    c, dd = d["T3c"], d["T3d"]
    rows = []
    for l in d["deltanet_layers"]:
        g = c["gamma_by_layer"][str(l)]
        o = c["offset_by_layer"][str(l)]
        rows.append(f"{l} & {g[1]:.2g} & {o['share_perp_in']:.2f} & {o['surv_span']:.2g} & {o['surv_perp']:.2g} & "
                    f"{dd['sharedness'][str(l)]:.2f} & {dd['erank_scene'][str(l)]:.1f} & {dd['erank_blank'][str(l)]:.1f} \\\\")
    s = ("\\begin{tabular}{rrrrrrrr}\n\\toprule\nlayer & median $\\Gamma$ & $\\perp$ share & survival (span) & "
         "survival ($\\perp$) & shared & erank scene & erank blank \\\\\n\\midrule\n" + "\n".join(rows) +
         "\n\\bottomrule\n\\end{tabular}\n")
    write("t3.tex", s)


if __name__ == "__main__":
    t1()
    t2()
    t1b()
    t3()
