"""Build summary.json and LaTeX tables from all available result files."""
import json, os, numpy as np
from figstyle import MODELS, MODEL_NAMES
RES = "/home/claude/bind/results"; PAP = "/home/claude/bind/paper"
ld = lambda p: json.load(open(p)) if os.path.exists(p) else None
S = {}
for m in MODELS:
    g = ld(f"{RES}/g0_{m}.json")
    if g is None or "info_text" not in g: continue
    S[m] = {"g0": g, "eval": ld(f"{RES}/eval_{m}.json"), "fix2": ld(f"{RES}/fix2_{m}.json"),
            "battery": ld(f"{RES}/battery_{m}.json"), "linmap": ld(f"{RES}/linmap_{m}.json")}
json.dump({m: {k: v for k, v in d.items()} for m, d in S.items()}, open(f"{RES}/summary.json", "w"))
f2 = lambda x: f"{x:.2f}"
# ---------------- Table 1: synthetic geometry
rows = []
for m, d in S.items():
    g = d["g0"]; geo = g["geometry"]["prenominal"]; x = g["xmodal"]
    post = [x[f]["dT_norm"] for f in ["relative", "predicative", "participle", "with"]]
    rows.append(" & ".join([MODEL_NAMES[m],
        f2(g["info_image"]), f2(min(g["info_text"].values())),
        f2(x["prenominal"]["swap_text"]), f2(x["prenominal"]["replace_text"]), f2(g["group"]["prenominal"]["acc"]),
        f2(g["dI_norm"]), f2(g["gI_norm"]), f2(x["prenominal"]["dT_norm"]), f2(np.mean(post)), f2(x["prenominal"]["gT_norm"]),
        f2(geo["pair_cos_binding"]), f2(geo["pair_cos_concept"]),
        f"{geo['8']['binding']:.3f}", f2(geo["8"]["concept"])]) + r" \\")
tab = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4.2pt}
\begin{tabular}{l cc ccc ccccc cc cc}
\toprule
 & \multicolumn{2}{c}{information} & \multicolumn{3}{c}{cross-modal accuracy} & \multicolumn{5}{c}{salience (difference norm)} & \multicolumn{2}{c}{matched cosine} & \multicolumn{2}{c}{$\overline{\cos^2}$, $k{=}8$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-11}\cmidrule(lr){12-13}\cmidrule(lr){14-15}
Model & img & txt & swap & repl. & group & $\|\Delta_I\|$ & $\|\Gamma_I\|$ & $\|\Delta_T\|_{\text{pre}}$ & $\|\Delta_T\|_{\text{post}}$ & $\|\Gamma_T\|$ & bind & conc. & bind & conc. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Synthetic two-object scenes. \emph{Information}: standardised colour-of-shape probe on scene--twin pairs (bag-of-words ceiling 0.50; text: minimum over the five frames). \emph{Cross-modal}: text choice for swaps and concept replacements, and the group criterion $G>0$ (prenominal captions). \emph{Salience}: mean norm of swap ($\Delta$) and concept ($\Gamma$) differences of unit embeddings; $\|\Delta_T\|_{\text{post}}$ averages the four postnominal frames. \emph{Alignment}: mean cosine between matched image and text differences, and mean squared principal cosine between the top-8 difference subspaces (random: $8/d$, i.e.\ 0.016 for $d{=}512$, 0.010 for $d{=}768$).}
\label{tab:main}
\end{table*}
"""
open(f"{PAP}/tab_main.tex", "w").write(tab)

# ---------------- Table 2: natural benchmarks with controls
rows = []
for m, d in S.items():
    e = d["eval"]
    if e is None: continue
    sc, bl, sh = e["sugarcrepe"], e["sc_blind"], e["sc_shuffled"]
    pp = e["scpp"]["swap_att"]
    rows.append(" & ".join([MODEL_NAMES[m],
        f2(sc["swap_att"]), f2(bl["swap_att"]), f2(sh["swap_att"]),
        f2(sc["swap_obj"]), f2(bl["swap_obj"]),
        f2(sc["replace_att"]), f2(bl["replace_att"]),
        f2(sc["add_att"]), f2(bl["add_att"]),
        f2(pp["itt_cap1"]), f2(pp["itt_cap2"]), f2(pp["tot"]),
        f2(e["aro_vga"]), f2(e["aro_blind"])]) + r" \\")
tab = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4.0pt}
\begin{tabular}{l ccc cc cc cc ccc cc}
\toprule
 & \multicolumn{3}{c}{swap-att} & \multicolumn{2}{c}{swap-obj} & \multicolumn{2}{c}{replace-att} & \multicolumn{2}{c}{add-att} & \multicolumn{3}{c}{SugarCrepe++ swap-att} & \multicolumn{2}{c}{ARO VG-A} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-13}\cmidrule(lr){14-15}
Model & acc & prior & shuf. & acc & prior & acc & prior & acc & prior & cap. & para. & text & acc & prior \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Natural-image benchmarks (text choice). \emph{prior}: the mean image embedding of the split replaces the image; \emph{shuf.}: images permuted within the split (mean of five permutations). SugarCrepe++: original caption (\emph{cap.}) and its paraphrase (\emph{para.}) against the swapped negative, and the text-only test (\emph{text}: is the caption closer to its paraphrase than to the negative).}
\label{tab:real}
\end{table*}
"""
open(f"{PAP}/tab_real.tex", "w").write(tab)

# ---------------- Table 3: repair
rows = []
cols = ["swap_att", "swap_obj", "replace_att", "add_att", "pp_swap_att", "aro_vga", "ret_r1"]
for m, d in S.items():
    f = d["fix2"]
    if f is None or "labclip_style" not in f: continue
    for nm, key in [("frozen", "baseline"), ("closed form", "ours_bind16"), ("LABCLIP-style", "labclip_style")]:
        v = f[key]["test"] if isinstance(f[key], dict) and "test" in f[key] else f[key]
        cells = []
        for c in cols:
            x = v[c]; b = f["baseline"][c]
            if nm == "frozen": cells.append(f2(x))
            else:
                dd = (x - b) * 100
                cells.append(f"{f2(x)}" + (r"\,{\scriptsize\textcolor{gray}{" + (f"+{dd:.1f}" if dd >= 0 else f"{dd:.1f}") + "}}"))
        rows.append((MODEL_NAMES[m] if nm == "frozen" else "") + " & " + nm + " & " + " & ".join(cells) + r" \\")
    rows.append(r"\midrule")
if rows and rows[-1] == r"\midrule": rows = rows[:-1]
tab = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{ll ccccccc}
\toprule
Model & read-out & swap-att & swap-obj & repl.-att & add-att & SC++ para. & ARO VG-A & R@1 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Linear read-outs fitted on COCO images disjoint from SugarCrepe with parser-generated negatives; gray numbers give the change in points. \emph{Closed form}: one-step estimator restricted to the 16-dimensional text binding subspace; \emph{LABCLIP-style}: linear text map trained with hard negatives. R@1: text-to-image retrieval among the 1{,}560 SugarCrepe images (sanity check of global alignment).}
\label{tab:repair}
\end{table*}
"""
open(f"{PAP}/tab_repair.tex", "w").write(tab)
print("models", list(S), "with eval", [m for m in S if S[m]["eval"]], "with fix2", [m for m in S if S[m]["fix2"] and "labclip_style" in S[m]["fix2"]])

# ---------------- Appendix: construction battery
order = ["pre_d1", "pre_d2", "pre_d3", "pre_d4", "next_to", "two_sentences", "mixed_pre_rel", "mixed_rel_pre", "predicative", "relative", "of_color", "possessive"]
ex = {"pre_d1": "a red square and a blue circle", "pre_d2": "a red big square and a blue big circle", "pre_d3": "a red big shiny square and \\dots",
      "pre_d4": "a red big shiny plain square and \\dots", "next_to": "a red square next to a blue circle", "two_sentences": "a red square. a blue circle.",
      "mixed_pre_rel": "a red square and a circle that is blue", "mixed_rel_pre": "a square that is red and a blue circle",
      "predicative": "the square is red and the circle is blue", "relative": "a square that is red and a circle that is blue",
      "of_color": "a square of red color and \\dots", "possessive": "the square's color is red and \\dots"}
Bm = [m for m in S if S[m]["battery"] is not None]
rows = []
for f in order:
    cells = []
    for m in Bm:
        b = S[m]["battery"]
        cells.append(f"{b[f]['swap_dist']:.2f}")
        cells.append(f"{b[f]['bind_probe']:.2f}")
    rows.append(r"\emph{" + ex[f] + "} & " + " & ".join(cells) + r" \\")
hdr = " & ".join([r"\multicolumn{2}{c}{" + MODEL_NAMES[m] + "}" for m in Bm])
sub = " & ".join([r"$\|\Delta_T\|$ & S" for m in Bm])
tab = r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{l """ + "cc" * len(Bm) + r"""}
\toprule
Construction & """ + hdr + r""" \\
 & """ + sub + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Construction battery (1{,}000 scenes, text only). $\|\Delta_T\|$: swap salience; S: salience-sensitive twin probe (bag-of-words ceiling 0.50). The standardised information probe is $\geq$0.97 for every construction and model.}
\label{tab:battery}
\end{table*}
"""
open(f"{PAP}/tab_battery.tex", "w").write(tab)
info_min = {m: min(S[m]["battery"][f].get("info_probe", np.nan) for f in order) for m in Bm}
print("battery info min", info_min)

# ---------------- compact repair table (main text)
rows = []
for m, d in S.items():
    f = d["fix2"]
    if f is None or "labclip_style" not in f: continue
    b = f["baseline"]; L = f["labclip_style"]; Cf = f["ours_bind16"]["test"]
    cells = [f"{b['swap_att']:.2f}"]
    for k in ["swap_att", "pp_swap_att", "aro_vga", "ret_r1"]:
        for v in (L, Cf):
            dd = (v[k] - b[k]) * 100
            cells.append(f"{dd:+.1f}")
    rows.append(MODEL_NAMES[m].replace("SigLIP2", "SigLIP 2") + " & " + " & ".join(cells) + r" \\")
tab = r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{l c rr rr rr rr}
\toprule
 & frozen & \multicolumn{2}{c}{swap-att} & \multicolumn{2}{c}{SC++ para.} & \multicolumn{2}{c}{ARO VG-A} & \multicolumn{2}{c}{R@1} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
Model & swap-att & L & C & L & C & L & C & L & C \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Change (points) from linear read-outs fitted on COCO images disjoint from SugarCrepe with parser-generated negatives. L: LABCLIP-style map trained with hard negatives; C: closed-form one-step estimator in the 16-dimensional text binding subspace. R@1: text-to-image retrieval among the 1{,}560 SugarCrepe images. Full results in Table~\ref{tab:repair_full}.}
\label{tab:repair}
\end{table}
"""
open(f"{PAP}/tab_repair_small.tex", "w").write(tab)
s = open(f"{PAP}/tab_repair.tex").read().replace(r"\label{tab:repair}", r"\label{tab:repair_full}")
open(f"{PAP}/tab_repair_full.tex", "w").write(s)
