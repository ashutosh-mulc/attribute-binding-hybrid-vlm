"""Removing attention against its midpoint (Section 6.5 and the appendix on the sum rule). Reads results/attention_removed.json (per pair) and checks the claims."""
import json, pathlib, re
import numpy as np
H_ = pathlib.Path(__file__).resolve().parent; J = json.loads((H_.parent / "order-in-state/results/attention_removed.json").read_text())
T = re.sub(r"\s+", " ", (H_ / "main.tex").read_text()); bad = []
def claim(t, ok):
    if re.sub(r"\s+", " ", t) not in T: bad.append("NOT IN THE PAPER: " + t)
    elif not ok: bad.append("DOES NOT MATCH: " + t)
def boot(f, *a, n=4000):
    r = np.random.default_rng(0); m = len(a[0]); v = [f(*(x[i] for x in a)) for i in (r.integers(0, m, m) for _ in range(n))]; return tuple(round(float(z), 2) + 0.0 for z in (f(*a), *np.quantile(v, [.025, .975])))
ex = lambda off, x, u: boot(lambda a, b, c: (a.mean() - (b.mean() + c.mean()) / 2) / c.mean(), *map(np.array, (off, x, u))); rel = lambda a, u: round(float(np.mean(a) / np.mean(u)), 2); R = {}
for k, v in J.items():
    u = v["usual"]; x = rel(v["attention_exchanged"], u); off = rel(v["attention_removed"], u) if "attention_removed" in v else rel(v["apart"], v["apart_usual"])
    R[k] = dict(exchanged=x, removed=off, mid=round((1 + float(np.mean(v["attention_exchanged"]) / np.mean(u))) / 2, 2)); print(k, v["n"], R[k])
a, b = J["Qwen3.5-0.8B mention"], J["Qwen3.5-2B mention"]; A, M = [[ex(v[w + "_removed"], v[w + "_exchanged"], v["usual"]) for v in (a, b)] for w in ("attention", "marks")]; print(A, M); Q = [R[f"Qwen3.5-{m} mention"] for m in ("0.8B", "2B")]; V = [R[f"Qwen3-VL-4B {d}"] for d in ("docci", "mention", "squad")]
claim(r"removing attention leaves 0.83 and 0.79 at 0.8B and 2B, against midpoints of 0.95 and 0.93", [q["removed"] for q in Q] == [.83, .79] and [q["mid"] for q in Q] == [.95, .93])
claim(r"it leaves nothing ($-$0.01 to 0.05), against 0.17 to 0.42", [v["removed"] for v in V] == [-.01, .05, .05] and [v["mid"] for v in V] == [.17, .42, .40])
claim(r"At 0.8B exchange leaves 0.91 and removal 0.83, at 2B 0.86 and 0.79", [q["exchanged"] for q in Q] == [.91, .86])
claim(r"is $-$0.13 [$-$0.14, $-$0.11] and $-$0.14 [$-$0.15, $-$0.13], as large as that of the marks on the same pairs with the question's state recomputed ($-$0.13 and $-$0.15)", A == [(-.13, -.14, -.11), (-.14, -.15, -.13)] and [m[0] for m in M] == [-.13, -.15])
claim(r"Exchanging attention gives $-$0.65 on photographs, $-$0.16 on the phrase question and $-$0.20 on the reader's question. Removing it gives $-$0.01, 0.05 and 0.05 against midpoints of 0.17, 0.42 and 0.40", [v["exchanged"] for v in V] == [-.65, -.16, -.20])
claim(r"There positions carry 17 to 42\% of the reversal", [round(100 * (1 + float(np.mean(J[f"Qwen3-VL-4B {d}"]["attention_exchanged"]) / np.mean(J[f"Qwen3-VL-4B {d}"]["usual"]))) / 2) for d in ("docci", "mention", "squad")] == [17, 42, 40])
print("\n".join(bad) or "all claims match")
