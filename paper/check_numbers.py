"""Every measured number in Sections 6.3 and 6.4, the abstract and Appendix G.3 that comes from the digests, checked against the digest line it names.
Usage: check_numbers.py. Each claim names model, data and question, so that a number cannot be taken from another run. Fails loudly.
Numbers of Sections 6.1 and 6.2 (CLEVR and the 300 SQuAD pairs of Table 7) come from runs whose files are not in this repository and are listed at the end."""
import contextlib, io, pathlib, re, sys
H = pathlib.Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):
    g = {"__file__": str(H / "make_shares.py"), "__name__": "x"}; argv, sys.argv = sys.argv, ["x"]; exec((H / "make_shares.py").read_text(), g); sys.argv = argv
A, B, D, E = (g[k] for k in "ABDE"); T = re.sub(r"\s+", " ", (H / "main.tex").read_text()); bad = []
Q = ("Q0.8B", "Q2B", "Q4B", "Q9B")
def claim(text, ok, why):
    n = T.count(re.sub(r"\s+", " ", text))
    if n < 1: bad.append(f"NOT IN THE PAPER (text changed?): {text}")
    elif not ok: bad.append(f"DOES NOT MATCH THE DATA: {text}   [{why}]")
S = lambda m, d, r="S": A[m, d]["s"][r][0]
read = [k for k in A if A[k]["follows"] >= 60 and k[0] != "VL4B"]
claim(r"from 94\% on photographs at 0.8B to about half on paragraphs at 7B and 9B", S("Q0.8B", "docci") == 94 and all(45 <= S(m, d) <= 58 for m in ("Olmo7B", "Q9B") for d in ("mention", "squad")), "A docci, mention, squad")
claim(r"Marks carry the largest share in all twelve rows of hybrids", len(read) == 12 and all(a["s"]["S"][0] > max(v[0] for r, v in a["s"].items() if r != "S" and v) for a in (A[k] for k in read)), "A, rows that follow the words")
claim(r"the share falls from 94\% at 0.8B to 70\% at 9B, while that of attention grows from 2 to 21\%", [S(m, "docci") for m in Q] == [94, 91, 88, 70] and (S("Q0.8B", "docci", "A"), S("Q9B", "docci", "A")) == (2, 21), "A docci")
claim(r"On paragraphs it falls from 71 to 54\% (phrase) and the state that the question starts from carries 21 to 35\%", (S("Q0.8B", "mention"), S("Q9B", "mention")) == (71, 54) and (min(S(*k, "Q") for k in read if k[1] != "docci" and k[0] in Q), max(S(*k, "Q") for k in read if k[1] != "docci" and k[0] in Q)) == (21, 35), "A mention, squad")
claim(r"In Olmo Hybrid marks carry 58 and 51\%, on the second question about as much as the question's state (40 and 47\%)", [S("Olmo7B", d, r) for r in "SQ" for d in ("mention", "squad")] == [58, 51, 40, 47], "A Olmo")
claim(r"within 4\% of the signal", max(a["bend"] for a in A.values()) <= 4, "A bend"); claim("within 0.001 logits", all(re.search(r"err 0\.000", l) for l in g["L"] if l.startswith("A")), "A err"); claim(r"intervals at most $\pm$2 points", all(v[1] <= 2 for k in read for v in A[k]["s"].values() if v), "A intervals")
rows = [B[m, "docci"] for m in Q] + [B[m, "squad"] for m in ("Q4B", "Q9B")] + [B[m, "mention"] for m in Q]; off = [r["marks-off"][0] for r in rows]; past = [r["other-past"][0] for r in rows]
claim(r"within 0.07 of zero in every row of Table~\ref{tab:ois}", all(abs(x) <= 7 for x in off[:6]) and all(abs(x) <= 7 for x in off[8:]), "B marks-off"); claim(r"while 0.8B and 2B keep 0.12 and 0.14 and miss our limit", (B["Q0.8B", "mention"]["marks-off"][0], B["Q2B", "mention"]["marks-off"][0]) == (12, 14), "B mention")
claim(r"The state of an unrelated input gives back 0.99 to 1.05", (min(past), max(past)) == (99, 105), "B other-past"); claim(r"(57 to 87\% right, Tables", (min(r["right"][0] for r in rows[4:]), max(r["right"][0] for r in rows[4:])) == (57, 87), "B right, squad and mention")
e = lambda m, c, k: E[m, "mention", c][k]
claim(r"pick the later paragraph on 96\% of pairs at 0.8B and on 94\% at 2B", (e("Q0.8B", "marks-off", "later"), e("Q2B", "marks-off", "later")) == (96, 94), "E mention")
claim(r"falls from 1.35 to 0.64", (e("Q0.8B", "marks-off", "D")[0], e("Q0.8B", "no-fading", "D")[0]) == (135, 64), "E mention"); claim(r"changes little (1.24)", e("Q0.8B", "no-overwriting", "D")[0] == 124, "E mention"); claim(r"Fading thus explains about half of the default", 0.45 < 1 - 64 / 135 < 0.58, "E mention")
claim(r"turns the lean from $-$0.46 to $-$1.70 and lowers the mean of the two words from 1 to 0.57", (e("Q0.8B", "usual", "D")[0], e("Q0.8B", "quest-exch", "D")[0]) == (-46, -170) and abs((e("Q0.8B", "quest-exch", "f")[0] + e("Q0.8B", "quest-exch", "l")[0]) / 2 - 57) <= 1, "E mention")
d = lambda d_, n, c, ms=Q: [D[m, d_, n][c][0] for m in ms]
claim(r"fall from 73, 85, 96 and 96\% right (0.8B to 9B) to 47 to 49\%, and back to 75, 78, 96 and 83\%", d("docci", 2, "together") == [73, 85, 96, 96] and (min(d("docci", 2, "apart")), max(d("docci", 2, "apart"))) == (47, 49) and d("docci", 2, "one-mark") == [75, 78, 96, 83], "D docci 2")
P = ("Q4B", "Q9B"); claim(r"On paragraphs it lifts 52 to 62\% at 4B and 52 to 75\% at 9B, against 72 and 90\% together", d("mention", 2, "apart", P) + d("mention", 2, "one-mark", P) + d("mention", 2, "together", P) == [52, 52, 62, 75, 72, 90], "D mention 2")
many = lambda c: [x for n in (4, 8) for x in d("docci", n, c)]; claim(r"one state is not enough (53 to 66\%)", (min(many("one-mark")), max(many("one-mark"))) == (53, 66), "D docci 4, 8"); claim(r"do better (57 to 76\%", (min(many("counted")), max(many("counted"))) == (57, 76), "D docci 4, 8")
x = lambda m, d_: (100 - B[m, d_]["marks-exch"][0]) / 2; near = lambda a, b: all(abs(p - q) <= 0.51 for p, q in zip(a, b))
claim(r"87, 84, 77 and 60\% on photographs (0.8B to 9B), against 94, 91, 88 and 70\% for the two words, and 69 and 60\% on the reader's question (4B and 9B), against 60 and 50\%", near([x(m, "docci") for m in Q], (87, 84, 77, 60)) and near([x(m, "squad") for m in P], (69, 60)) and [S(m, "squad") for m in P] == [60, 50], "B marks-exch, A")
print("\n".join(bad) or "all claims match the digest lines they name"); print("not checked here, no raw files in this repository: Sections 6.1 and 6.2, and the tables of the earlier runs (Appendix, \"The Mark Itself\" and the CLEVR tables), Figure 5"); sys.exit(bool(bad))
