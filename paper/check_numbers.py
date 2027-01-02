"""Every measured number in Sections 6.3 and 6.4, the abstract and Appendix G.3 that comes from the digests, checked against the digest line it names.
Usage: check_numbers.py. Each claim names model, data and question, so that a number cannot be taken from another run. Fails loudly.
Numbers of Sections 6.1 and 6.2 are checked by make_runs.py and make_clevr.py, those of the sum rule by make_law.py."""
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
claim(r"In Olmo Hybrid they carry 58 and 51\%, the question's state 40 and 47\%", [S("Olmo7B", d, r) for r in "SQ" for d in ("mention", "squad")] == [58, 51, 40, 47], "A Olmo")
claim(r"The mean signal departs from a sum of four effects by at most 4\%", max(a["bend"] for a in A.values()) <= 4, "A bend"); claim("within 0.001 logits", all(re.search(r"err 0\.000", l) for l in g["L"] if l.startswith("A")), "A err"); claim(r"intervals at most $\pm$2 points", all(v[1] <= 2 for k in read for v in A[k]["s"].values() if v), "A intervals")
rows = [B[m, "docci"] for m in Q] + [B[m, "squad"] for m in ("Q4B", "Q9B")] + [B[m, "mention"] for m in Q]; off = [r["marks-off"][0] for r in rows]; past = [r["other-past"][0] for r in rows]
claim(r"within 0.07 of zero in every row of Appendix Table~\ref{tab:ois}", all(abs(x) <= 7 for x in off[:6]) and all(abs(x) <= 7 for x in off[8:]), "B marks-off"); claim(r"and 0.02 to 0.14 on the phrase question", sorted(B[m, "mention"]["marks-off"][0] for m in ("Q0.8B", "Q2B", "Q4B", "Q9B")) == [2, 7, 12, 14], "B mention")
claim(r"One unrelated input does as well (0.99 to 1.05 over eight words", (min(past), max(past)) == (99, 105), "B other-past"); claim(r"(57 to 87\% right, Tables", (min(r["right"][0] for r in rows[4:]), max(r["right"][0] for r in rows[4:])) == (57, 87), "B right, squad and mention")
e = lambda m, c, k: E[m, "mention", c][k]

RD = g["RD"]; off_ = lambda c: [1 - E[m, d_, c]["D"][0] / E[m, d_, "marks-off"]["D"][0] for d_, m in RD if (m, d_, c) in E]; late = [E[m, d_, "marks-off"]["later"] for d_, m in RD]
claim(r"In all ten rows, \emph{first} and \emph{last} both pick the later input on most pairs (71 to 98\%", len(late) == 10 and (min(late), max(late)) == (71, 98), "E later")
claim(r"36 to 62\% of the lean to the later input disappear", (round(100 * min(off_("no-fading"))), round(100 * max(off_("no-fading")))) == (36, 62) and len(off_("no-fading")) == 7, "E no-fading"); claim(r"Keeping it from being overwritten removes at most 14\%", round(100 * max(off_("no-overwriting"))) == 14, "E no-overwriting")
F, X = g["F"], g["X"]; o = lambda c: [F["Olmo7B", d_][c][0] for d_ in ("mention", "squad")]
PK = list(F); eo, so = [F[k]["entries-only"][0] for k in PK], [F[k]["state-only"][0] for k in PK]; verdict = {k: g["place"](*k) for k in PK}
claim(r"the stored entries of the usual pass alone keep 0.43 to 0.92 of the signal in eight rows, its final state alone 0.02 to 0.30", len(PK) == 8 and (min(eo), max(eo), min(so), max(so)) == (43, 92, 2, 30), "F"); claim(r"By our rule the mark is in the entries in three rows and in both in the other five", sorted(k for k in PK if verdict[k] == "entries") == [("Q0.8B", "docci"), ("Q0.8B", "mention"), ("Q4B", "docci")] and "state" not in verdict.values() and all(verdict[k] == "both" for k in PK if k[0] in ("Q9B", "Olmo7B")), "F, rule")
claim(r"at 9B on photographs the two parts add up to 0.54 only", F["Q9B", "docci"]["entries-only"][0] + F["Q9B", "docci"]["state-only"][0] == 54, "F"); claim(r"With neither, 0.16 of the signal is left at 0.8B and 0.11 in Olmo Hybrid on the phrase question, above our limit", (F["Q0.8B", "mention"]["none"][0], F["Olmo7B", "mention"]["none"][0]) == (16, 11) and sum(abs(F[k]["none"][0]) > 10 for k in PK) == 2, "F none")
claim(r"keeps 0.11 and 0.08 of the signal after a reset and 1.10 and 0.99 with another paragraph's state", o("none") + o("other-past") == [11, 8, 110, 99], "F Olmo")
T3 = X["three_inputs"]; claim(r"4B and 9B get at least 93\% right for every place. Without marks it is 37 and 32\% for \emph{first} and 65 and 69\% for \emph{last}", min(T3["Q4B docci"]["usual"] + T3["Q9B docci"]["usual"]) == .93 and [T3[f"{m} docci"]["marks_off"][k] for k in (0, 3) for m in ("Q4B", "Q9B")] == [.37, .32, .65, .69], "report, three inputs")
K = X["content_right"]; claim(r"On photographs at 4B and 9B they fall from 91 to 68\% and from 96 to 77\%", [K[f"{m} {d_}"][c] for d_ in ("squad", "docci") for m in ("Q4B", "Q9B") for c in ("usual", "marks_off")] == [.81, .83, .87, .86, .91, .68, .96, .77], "report, content")
assert all(K[f"{m} docci"]["marks_off"] > K[f"{m} docci"]["usual"] - .03 for m in ("Q0.8B", "Q2B"))
claim(r"counted states give 85 and 66\% at 4B and 92 and 89\% at 9B on the phrase question, against 99, 95, 100 and 100\% together", [round(100 * X["labels"]["Q4B mention"][c_][2]) for c_ in ("counted", "together")] == [66, 95], "report, labels")
W = X["two_inputs_with_labels"]; w = lambda d_, c, ms=Q: [round(100 * W[f"{m} {d_}"][c]) for m in ms]
claim(r"With both they reach 85 and 86\% at 4B and 9B on the reader's question and 100\% on the phrase question, against 51 to 54\% with labels alone and 86, 88 and 100\% in one prompt", w("squad", "apart_one_state", ("Q4B", "Q9B")) + w("squad", "together", ("Q4B", "Q9B")) + w("squad", "apart", ("Q4B", "Q9B")) == [85, 86, 86, 88, 54, 51] and w("mention", "apart_one_state", ("Q4B", "Q9B")) + w("mention", "together", ("Q4B", "Q9B")) == [100] * 4 and w("mention", "apart", ("Q4B", "Q9B")) == [53, 51], "report, labels")
LB = X["labels"]; lb = lambda c: [round(100 * LB[f"{m} mention"][c][j]) for m in ("Q4B", "Q9B") for j in (1, 2)]; claim(r"counted states give 85 and 66\% at 4B and 92 and 89\% at 9B on the phrase question, against 99, 95, 100 and 100\% together", lb("counted") == [85, 66, 92, 89] and lb("together") == [99, 95, 100, 100], "report, labels")
RP = {}
for l in (g["R"] / "digest_h100.txt").read_text().splitlines():
    m_ = re.match(r"D\d+ (\S+ docci N\d) \| (.*?) \|", l)
    if m_: RP.setdefault(m_[1], []).append([int(x) for x in re.findall(r" (\d+)\+-", " " + m_[2])])
claim(r"No value of the table moved by more than 3 points", max(abs(a - b) for v in RP.values() for w_ in [v[-2:]] if len(v) > 1 and len(w_[0]) == len(w_[1]) for a, b in zip(*w_)) == 3, "D, two runs")
claim(r"66, 70, 85 and 86\% (0.8B to 9B, reader's question) against 66, 73, 86 and 88\%, for two photographs 75, 70, 89 and 96\% against 76, 73, 89 and 97\%", w("squad", "apart_one_state") + w("squad", "together") + w("docci", "apart_one_state") + w("docci", "together") == [66, 70, 85, 86, 66, 73, 86, 88, 75, 70, 89, 96, 76, 73, 89, 97], "report, labels")
V = [v["last_words"] - v["first_words"] for v in X["fading_share_logits"].values()]; claim(r"In all eight pairs of size and dataset, fading adds more to the signal of words for the last place than to that of words for the first place, by 0.24 to 0.97 logits", len(V) == 8 and (round(min(V), 2), round(max(V), 2)) == (.24, .97), "report, words")
claim(r"turns the lean on the phrase question at 0.8B from $-$0.46 to $-$1.70 and lowers the mean of the two words from 1 to 0.57", (e("Q0.8B", "usual", "D")[0], e("Q0.8B", "quest-exch", "D")[0]) == (-46, -170) and abs((e("Q0.8B", "quest-exch", "f")[0] + e("Q0.8B", "quest-exch", "l")[0]) / 2 - 57) <= 1, "E mention")
d = lambda d_, n, c, ms=Q: [D[m, d_, n][c][0] for m in ms]
claim(r"fall from 73, 85, 96 and 96\% right (0.8B to 9B) to 47 to 49\%, and back to 75, 78, 96 and 83\%", d("docci", 2, "together") == [73, 85, 96, 96] and (min(d("docci", 2, "apart")), max(d("docci", 2, "apart"))) == (47, 49) and d("docci", 2, "one-mark") == [75, 78, 96, 83], "D docci 2")
P = ("Q4B", "Q9B")
many = lambda c: [x for n in (4, 8) for x in d("docci", n, c)]; claim(r"no model exceeds the cap (53 to 66\%)", (min(many("one-mark")), max(many("one-mark"))) == (53, 66), "D docci 4, 8"); rg_ = lambda v: (min(v), max(v)); tx = lambda c: rg_([x for n in (4, 8) for x in d("mention", n, c, ("Q0.8B", "Q4B", "Q9B"))]); claim(r"On paragraphs counted states do not help (48 to 57\% against 52 to 59\% with one state), where even one prompt gives only 48 to 66\%", (tx("counted"), tx("one-mark"), tx("together")) == ((48, 57), (52, 59), (48, 66)), "D mention 4, 8"); claim(r"with positions alone the models are at chance (47 to 52\% on photographs)", rg_([x for n in (2, 4, 8) for x in d("docci", n, "apart")]) == (47, 52), "D docci apart"); claim(r"do better (57 to 76\%", (min(many("counted")), max(many("counted"))) == (57, 76), "D docci 4, 8")
x = lambda m, d_: (100 - B[m, d_]["marks-exch"][0]) / 2; near = lambda a, b: all(abs(p - q) <= 0.51 for p, q in zip(a, b))
claim(r"87, 84, 77 and 60\% on photographs (0.8B to 9B), against 94, 91, 88 and 70\% for the two words, and 69 and 60\% on the reader's question (4B and 9B), against 60 and 51\%", near([x(m, "docci") for m in Q], (87, 84, 77, 60)) and near([x(m, "squad") for m in P], (69, 60)) and [S(m, "squad") for m in P] == [60, 51], "B marks-exch, A")
print("\n".join(bad) or "all claims match the digest lines they name"); print("the other numbers are checked by make_runs.py, make_law.py and make_clevr.py"); sys.exit(bool(bad))
