"""Write lean_index.tex (Appendix A) from the Lean sources: every named theorem, per file, with its docstring's first
sentence when it has one.  python3 paper_v4_math/paper/make_lean_index.py"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "BindingTheory", "BindingTheory")
FILES = [("Quadruple", "Decisions on twin quadruples (Section 2)"),
         ("Hybrid/Basic", "Hybrid decoder, simulation (Section 3)"),
         ("Hybrid/Layout", "Two images, four channels (Section 4)"),
         ("Hybrid/Donor", "Donor states, mirror (Section 4)"),
         ("Twin", "From hidden states to decisions (Section 4)"),
         ("DeltaRule", "The gated delta rule (Section 5)"),
         ("Channels", "Möbius decomposition over channels (Section 6)"),
         ("Routes", "Recovery, two-route Shapley, bias and sensitivity (Section 6)"),
         ("Decoupling", "First-order decoupling criterion (Section 6)"),
         ("Selection", "Flag odds and dilution (Section 6)")]


def nm(s):
    return s.replace("₁", "1").replace("₂", "2")


def tex(s):
    s = s.replace("\\", "\\textbackslash{}")
    for a, b in (("_", "\\_"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("$", "\\$"), ("{", "\\{"), ("}", "\\}")):
        s = s.replace(a, b)
    return s


UNI = {"η": r"$\eta$", "α": r"$\alpha$", "β": r"$\beta$", "Γ": r"$\Gamma$", "Φ": r"$\Phi$", "≤": r"$\le$",
       "≥": r"$\ge$", "⟪": r"$\langle$", "⟫": r"$\rangle$", "‖": r"$\|$", "∘": r"$\circ$", "→": r"$\to$",
       "≠": r"$\ne$", "∑": r"$\sum$", "ᗮ": r"$^\perp$", "₁": r"$_1$", "₂": r"$_2$", "ε": r"$\varepsilon$",
       "κ": r"$\kappa$", "σ": r"$\sigma$", "φ": r"$\varphi$", "ρ": r"$\rho$", "δ": r"$\delta$", "θ": r"$\theta$",
       "Δ": r"$\Delta$", "⊆": r"$\subseteq$", "∈": r"$\in$", "×": r"$\times$", "·": r"$\cdot$", "…": r"\dots{}",
       "ʷ": r"$^w$", "ᶻ": r"$^z$", "–": "--", "—": "---", "’": "'", "“": "``", "”": "''", "⁻": r"$^{-}$", "¹": r"$^1$",
       "ℓ": r"$\ell$", "∀": r"$\forall$", "∃": r"$\exists$", "⇒": r"$\Rightarrow$", "↔": r"$\leftrightarrow$",
       "ö": r"\"o", "λ": r"$\lambda$", "μ": r"$\mu$", "ᵀ": r"$^\top$"}


def uni(s):
    for a, b in UNI.items():
        s = s.replace(a, b)
    return s


out = []
total_lines = total_thm = 0
for f, title in FILES:
    path = os.path.join(SRC, f + ".lean")
    s = open(path).read()
    total_lines += s.count("\n")
    items = []
    for m in re.finditer(r"(?:/--((?:(?!-/)[\s\S])*?)-/\s*)?(?:set_option[^\n]*\n|omit[^\n]*\n|open[^\n]*in\n)*"
                         r"theorem\s+([^\s(:{\[]+)", s):
        doc, name = m.group(1), m.group(2)
        items.append((name, doc))
    total_thm += len(items)
    out.append(f"\\paragraph{{\\texttt{{{tex(f)}.lean}}: {title}.}} {len(items)} theorems. ")
    names = []
    for name, doc in items:
        if doc:
            d = " ".join(doc.split())
            d = re.sub(r"\*\*([^*]+)\*\*", r"\1", d)
            d = d.split(". ")[0].rstrip(".")
            d = re.sub(r"`([^`]*)`", r"\1", d)
            d = uni(tex(d))
            ok = len(d) < 110 and all(ord(ch) < 128 for ch in d)
            names.append(f"\\texttt{{{tex(nm(name))}}} ({d})" if ok else f"\\texttt{{{tex(nm(name))}}}")
        else:
            names.append(f"\\texttt{{{tex(nm(name))}}}")
    out.append(", ".join(names) + ".\n")

head = (f"The project \\texttt{{BindingTheory}} (Lean v4.38.0-rc2, Mathlib at the matching tag) has {total_lines:,} lines "
        f"in {len(FILES)} files and {total_thm} named theorems; with auxiliary declarations, 605 declarations in all. "
        "\\texttt{lake build} completes without errors and no file contains \\texttt{sorry}, \\texttt{admit}, "
        "\\texttt{axiom} or \\texttt{native\\_decide}. An audit command (\\texttt{Audit.lean}, shipped with the project) "
        "collects the axioms of every declaration in the \\texttt{BindingTheory} modules: none uses any axiom other "
        "than \\texttt{propext}, \\texttt{Classical.choice} and \\texttt{Quot.sound}. Theorem names below are those "
        "cited in the text; descriptions are the first sentence of each docstring.\n\n").replace("{,}", "{,}")
open(os.path.join(HERE, "lean_index.tex"), "w").write(head.replace(f"{total_lines:,}", f"{total_lines:,}".replace(",", "{,}")) + "\n".join(out))
open(os.path.join(HERE, "lean_numbers.tex"), "w").write(
    f"\\newcommand{{\\LeanLines}}{{{total_lines:,}}}\n\\newcommand{{\\LeanThms}}{{{total_thm}}}\n".replace(",", "{,}"))
print(total_lines, "lines,", total_thm, "theorems")
