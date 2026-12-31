"""Appendix table of all route combinations, from the stored per-question results. Usage: make_combos.py RESULTS_FOLDER > table.tex"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "order-in-state/src"))
import warnings; warnings.filterwarnings("ignore")
from order_in_state.digest import combos, follows, _whole
from order_in_state.report import load
R = pathlib.Path(sys.argv[1])          # folder with Qwen3.5-0.8B/full/... and Qwen3.5-2B/full/...
ROWS = [("DOCCI photographs", "docci"), ("SQuAD paragraphs, does it mention a phrase", "mention"), ("SQuAD paragraphs, does it answer a reader's question", "squad")]
n = lambda x: f"${round(100*x)}$" if x >= -0.005 else f"$-{abs(round(100*x))}$"
pm = lambda t: f"{n(t[0])} {{\\tiny$\\pm${max(1, round(50*(t[2]-t[1])))}}}"
out, facts = [], {}
for title, d in ROWS:
    out.append(r"\multicolumn{9}{@{}l}{\emph{" + title + r"}} \\")
    for m in ("0.8B", "2B"):
        K = _whole(load(R / f"Qwen3.5-{m}/full/{d}/combos.jsonl")); c = combos(K)
        f = follows([r for r in K if r["combo"] == "0000"])[0]; s = c["share"]
        facts[m, d] = dict(follows=f, right=c["right"][0], err=c["err"], bend=c["bend"], alone=c["alone"][0], all=c["all"][0], n=c["n"], **{k: v[0] for k, v in s.items()})
        out.append(f"Qwen3.5 {m}" + ("" if f >= 60 else r"$^{\circ}$") + f" & {round(f)} & {round(100*c['right'][0])} & {pm(s['S'])} & {pm(s['A'])} & {pm(s['P'])} & {pm(s['Q'])} & {n(c['alone'][0])} & {n(c['all'][0])} " + r"\\")
    out.append(r"\midrule")
out[-1] = r"\bottomrule"
print(r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & right for & questions & \multicolumn{4}{c}{share of the full reversal (\%)} & \multicolumn{2}{c}{signal left (\%)} \\
\cmidrule(lr){4-7}\cmidrule(l){8-9}
 & both words (\%) & right (\%) & marks & attention & positions & question's state & marks exch. & all exch. \\
\midrule
""" + "\n".join(out) + r"""
\end{tabular}
\caption{All 16 combinations of exchanged routes, \emph{first} and \emph{last}, 200 pairs (199 in the last row, which lacks 7\% of its questions), with 95\% bootstrap intervals over pairs. Each route takes its value from the
prompt as given or from the prompt with the inputs in the other order. The share of a route is its average effect over all orders of
adding the four exchanges, so the shares sum to the whole reversal. \emph{Right for both words} uses $H$ (Section~\ref{sec:binding}), in which a preference for \yes{} or \no{} cancels. \emph{Questions right} is plain
accuracy, chance is 50. $^{\circ}$Does not follow the words, so not read.}
\label{tab:combos}
\end{table*}""")
print(json.dumps({" ".join(k): {a: round(float(b), 5) for a, b in v.items()} for k, v in facts.items()}, indent=0), file=sys.stderr)
