"""Check that every declaration named in lean_map.tex exists in the Lean file listed beside it.
  python3 paper_v4_math/paper/check_lean_map.py   (exit status 1 on any missing name)"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "BindingTheory", "BindingTheory")

names = {}
for f in glob.glob(SRC + "/*.lean") + glob.glob(SRC + "/*/*.lean"):
    key = os.path.relpath(f, SRC)[:-5]
    found = set()
    for m in re.finditer(r"^\s*(?:private |protected |noncomputable )*(?:theorem|def|structure|inductive|abbrev|lemma)"
                         r"\s+([^\s(:{\[]+)", open(f).read(), re.M):
        n = m.group(1)
        found.update({n, n.split(".")[-1], ".".join(n.split(".")[-2:])})
    names[key] = found

bad = 0
tex = open(os.path.join(HERE, "lean_map.tex")).read()
for f, decls in re.findall(r"&\s*([A-Za-z]+(?:/[A-Za-z]+)?)\s*&\s*(.*?)\\\\", tex, re.S):
    if f == "File":
        continue
    if f not in names:
        print("no such file:", f)
        bad += 1
        continue
    for d in re.findall(r"\\texttt\{([^}]*)\}", decls):
        d = d.replace("\\_", "_")
        if d not in names[f]:
            print("missing:", f, d)
            bad += 1
print("lean_map.tex:", "all declarations found" if not bad else f"{bad} problem(s)")
sys.exit(1 if bad else 0)
