"""Write lean_index.tex (Table of Lean files, Appendix B) and lean_numbers.tex from the Lean sources.
  python3 paper_v4_math/paper/make_lean_index.py

The theorem-to-declaration map (lean_map.tex) is written by hand. Check it with check_lean_map.py.
LEAN_DECLS is the number of declarations reported by BindingTheory/Audit.lean (run it after any change to the sources)."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "BindingTheory", "BindingTheory")
LEAN_DECLS = 874  # `lake env lean Audit.lean`: "declarations: 874, theorems: 537, non-standard axiom uses: 0" (23 Dec 2026, 16 modules)
FILES = [("Quadruple", "Decision measures of twin quadruples"),
         ("Hybrid/Basic", "Wirings, layers and the simulation theorem"),
         ("Hybrid/Layout", "Two images, four channels, order symmetry"),
         ("Hybrid/Donor", "Donor states and the mirror law"),
         ("Twin", "From hidden states to decisions"),
         ("DeltaRule", "The gated delta rule"),
         ("Channels", "Möbius decomposition over channels"),
         ("Routes", "Recovery, bias and sensitivity"),
         ("Decoupling", "First-order decoupling criterion"),
         ("Selection", "Flag odds and dilution"),
         ("Metric", "Which channel conclusions survive a change of metric"),
         ("Paths", "Dividends of path-additive effects"),
         ("Repair", "A theorem of alternatives for first-order repairs"),
         ("FiniteRepair", "From first-order certificates to finite repairs"),
         ("Hybrid/Interface", "The interface between earlier and later tokens"),
         ("Hybrid/InterfaceRun", "Mixed factorial cells as runs on an interface")]


def thousands(n):
    return f"{n:,}".replace(",", "{,}")


rows = []
total_lines = total_thm = 0
for f, title in FILES:
    s = open(os.path.join(SRC, f + ".lean")).read()
    lines = s.count("\n")
    thms = len(re.findall(r"^(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+)?(?:theorem|lemma)\s", s, re.M))
    total_lines += lines
    total_thm += thms
    rows.append(f"\\texttt{{{f}}} & {title} & {thms} & {thousands(lines)} \\\\")

table = ("\\begin{tabular}{@{}llrr@{}}\n\\toprule\nFile & Contents & Theorems and lemmas & Lines \\\\\n\\midrule\n"
         + "\n".join(rows)
         + f"\n\\midrule\nTotal & & {total_thm} & {thousands(total_lines)} \\\\\n\\bottomrule\n\\end{{tabular}}\n")
open(os.path.join(HERE, "lean_index.tex"), "w").write(table)
open(os.path.join(HERE, "lean_numbers.tex"), "w").write(
    f"\\newcommand{{\\LeanLines}}{{{thousands(total_lines)}}}\n\\newcommand{{\\LeanThms}}{{{total_thm}}}\n"
    f"\\newcommand{{\\LeanDecls}}{{{LEAN_DECLS}}}\n\\newcommand{{\\LeanFiles}}{{{len(FILES)}}}\n")
print(total_lines, "lines,", total_thm, "theorems,", LEAN_DECLS, "declarations")
