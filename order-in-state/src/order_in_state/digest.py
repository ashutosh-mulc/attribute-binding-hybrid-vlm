"""Everything worth sending back, short enough for one screen. All numbers are whole per cent of the ordinary order signal
unless the header says otherwise, "+-" is half the width of the 95 % interval (content pairs resampled). Every line ends in
three letters computed from the line, so a mistyped digit is found by `ois check`.
"""
from __future__ import annotations

import itertools
import json
import math
import re
import zlib
from pathlib import Path

import numpy as np

from .report import boot, boot_ratio, margin, right

ABC = "ABCDEFGHJKLMNPQRSTUVWXYZ"
SHORT = {"R0E1F1": "marks-off", "attention cut": "att-cut", "unrelated input": "other-past", "transplant marks": "marks-exch", "transplant carried state": "quest-exch", "position swap": "pos-exch"}
WHAT = dict(docci="docci", squad="squad", mention="mention", clevr="clevr", gqa="gqa", drawn="drawn")


def code(line):
    h = zlib.crc32(re.sub(r"\s+", " ", line).strip().encode()) % 24 ** 3
    return ABC[h // 576] + ABC[h // 24 % 24] + ABC[h % 24]


def _pm(t, scale=100):
    return f"{round(scale * t[0])}+-{math.ceil(scale * (t[2] - t[1]) / 2 - 1e-9)}" if all(map(math.isfinite, t)) else "na"


def _short(model):
    m = re.sub(r"(-Instruct.*|-DPO.*)$", "", model)
    return re.sub("Qwen3.5-", "Q", re.sub("Qwen3-VL-", "VL", re.sub("granite-4.0-h-", "Gr", m))).replace("Olmo-Hybrid", "Olmo7B")


def combos(rows, n=2000, seed=0):
    """Shares of the reversal per route, with intervals, from the mean margin of every combination."""
    names = [r for r, c in zip("SAPQ", rows[0]["combo"]) if c != "-"]
    at = [i for i, c in enumerate(rows[0]["combo"]) if c != "-"]
    cells = list(itertools.product((0, 1), repeat=len(names)))
    groups = sorted({r["cluster"] for r in rows})
    gi, ci = {g: i for i, g in enumerate(groups)}, {c: i for i, c in enumerate(cells)}
    tot, cnt = np.zeros((len(groups), len(cells))), np.zeros((len(groups), len(cells)))
    for r in rows:
        c = ci[tuple(int(r["combo"][i]) for i in at)]
        tot[gi[r["cluster"]], c] += r["margin"]; cnt[gi[r["cluster"]], c] += 1
    X = np.array(cells)

    def stat(idx):
        v = tot[idx].sum(0) / cnt[idx].sum(0)
        v = v / v[0]
        k, out = len(names), []
        for j in range(k):
            s = 0.0
            for i, c in enumerate(cells):
                if c[j] == 0:
                    other = sum(c); w = math.factorial(other) * math.factorial(k - 1 - other) / math.factorial(k)
                    s += w * (v[ci[c[:j] + (1,) + c[j + 1:]]] - v[i])
            out.append(-s / 2)                                         # 1 = this route alone accounts for the full reversal
        D = np.c_[np.ones(len(X)), X]
        fit = D @ np.linalg.lstsq(D, v, rcond=None)[0]
        alone = v[ci[(1,) + (0,) * (k - 1)]]
        return np.array([*out, v[-1], np.abs(v - fit).max(), alone])
    full = stat(np.arange(len(groups)))
    r = np.random.default_rng(seed)
    B = np.array([stat(r.integers(0, len(groups), len(groups))) for _ in range(n)])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    t = [(full[i], lo[i], hi[i]) for i in range(len(full))]
    err = [abs(x["margin"] + x["other_prompt"]) for x in rows if "other_prompt" in x]
    zero = "".join("0" if i in at else "-" for i in range(4))
    base = [x for x in rows if x["combo"] == zero]
    one = [abs(x["margin"] - x["one_pass"]) for x in rows if "one_pass" in x]
    return dict(n=len(groups), right=boot(base, right), logits=np.mean([x["margin"] for x in base]), share=dict(zip(names, t)), all=t[-3], bend=full[-2], alone=t[-1],
                err=max(err + one), names=names)


def load(path):
    """A run that was killed can leave one half-written line. It is skipped, and the question it belongs to counts as unfinished."""
    rows = []
    for x in Path(path).read_text().splitlines() if Path(path).exists() else []:
        try:
            rows.append(json.loads(x))
        except ValueError:
            pass
    return rows


def _whole(rows):
    """Only questions with every combination: a run that is still going, or was killed, leaves the last ones half done."""
    n = {}
    for r in rows:
        n[r["id"]] = n.get(r["id"], 0) + 1
    want = 2 ** (4 - rows[0]["combo"].count("-")) if rows else 0
    return [r for r in rows if n[r["id"]] == want]


def _whole2(rows):
    n = {}
    for r in rows:
        n[r["id"]] = n.get(r["id"], 0) + 1
    return [r for r in rows if n[r["id"]] in (4, 5)]


def follows(rows, words=("first", "last")):
    """The paper's measure. H of a word: right minus wrong, summed over both questions and both orders, so that a preference
    for one answer or one input cancels. Returns the share of pairs with H > 0 for both words, and the share of pairs and
    words with H > 0 over all words that were asked."""
    H, n = {}, {}
    for r in rows:
        if r["about"] in (0, 1):
            k = r["cluster"], r["word"]
            H[k] = H.get(k, 0.0) + r["margin"]; n[k] = n.get(k, 0) + 1
    H = {k: v for k, v in H.items() if n[k] == 4}
    both = [all(H[c, w] > 0 for w in words) for c in {c for c, _ in H} if all((c, w) in H for w in words)]
    return (100 * np.mean(both) if both else float("nan")), (100 * np.mean([v > 0 for v in H.values()]) if H else float("nan"))


def two_signs(rows, families=None, n=2000):
    """H of the words for the first place and of the words for the last place, per pair, in logits. Their mean is word use W.
    Half their difference is a preference for the later input that no word controls."""
    H, k = {}, {}
    for r in rows:
        if r["about"] in (0, 1):
            fam = "first" if r.get("family", {"first": "primacy", "last": "recency"}.get(r["word"])) == "primacy" else "last"
            key = r["cluster"], fam
            H[key] = H.get(key, 0.0) + r["margin"]; k[key] = k.get(key, 0) + 1
    cl = sorted({c for c, _ in H if (c, "first") in H and (c, "last") in H})
    return np.array([[H[c, f] / k[c, f] for f in ("first", "last")] for c in cl])


def _signs(rows, base):
    x, u = two_signs(rows), two_signs(base)
    w = u.mean()                                           # usual word use, the unit
    m = x.mean(0) / w
    return f"f{100 * m[0]:+.0f} l{100 * m[1]:+.0f}"


DEFAULT = {"R1E1F1": "usual", "R0E1F1": "marks-off", "R0E1F0": "no-fading", "R0E0F1": "no-overwriting", "R0E0F0": "neither", "attention cut + routes off": "neither,no-attention",
           "unrelated input": "other-past", "transplant carried state": "quest-exch"}


def default(by, n=2000):
    """first and last only. f, l: H of each word. D: half their difference, the lean to the later input. All in % of the usual word use, with
    95 % half-widths over pairs. later: share of pairs on which both words pick the later input. no-fading and no-overwriting: marks are removed,
    and the memory of the first input is kept from fading, or from being overwritten, while the second is read."""
    H = {}
    for c, s in DEFAULT.items():
        k = {}
        for r in by.get(c, []):
            if r["about"] in (0, 1) and r["word"] in ("first", "last"):
                k.setdefault((r["cluster"], r["word"]), []).append(r["margin"])
        if k:
            H[s] = {q: np.mean(v) for q, v in k.items() if len(v) == 4}
    cl = sorted(q for q in {q for q, _ in H.get("usual", {})} if all((q, w) in h for h in H.values() for w in ("first", "last")))
    if len(cl) < 3:
        return f"n{len(cl)} too few complete pairs"
    X = {s: np.array([[h[q, "first"], h[q, "last"]] for q in cl]) for s, h in H.items()}
    I = np.random.default_rng(0).integers(0, len(cl), (n, len(cl))); u, U = X["usual"].mean(), X["usual"].mean(1)[I].mean(1)
    hw = lambda v: 50 * np.subtract(*np.percentile(v[I].mean(1) / U, [97.5, 2.5]))
    out = []
    for s, x in X.items():
        d = (x[:, 1] - x[:, 0]) / 2
        out.append(f"{s} f{100 * x[:, 0].mean() / u:+.0f}+-{hw(x[:, 0]):.0f} l{100 * x[:, 1].mean() / u:+.0f}+-{hw(x[:, 1]):.0f} D{100 * d.mean() / u:+.0f}+-{hw(d):.0f} later{100 * np.mean((x[:, 0] < 0) & (x[:, 1] > 0)):.0f}")
    return f"n{len(cl)} | " + " | ".join(out)


def _pc(x):
    return "na" if x != x else str(round(x))


def _folder(d):
    A, B, C, D, E, F = [], [], [], [], [], []
    model, preset, name = d.parts[-3:]
    who = f"{_short(model)} {name}" + ("" if preset == "full" else f" ({preset})")
    K = _whole(load(d / "combos.jsonl"))
    if K:
        c = combos(K)
        parts = [f"{r} {_pm(c['share'][r])}" if r in c["share"] else f"{r} -" for r in "SAPQ"]
        zero = min(r["combo"] for r in K)
        A.append(f"{who} | n{c['n']} follows {_pc(follows([r for r in K if r['combo'] == zero])[0])} right {round(100 * c['right'][0])} logit {c['logits']:.1f} | {' '.join(parts)} | all {_pm(c['all'])} S-only {_pm(c['alone'])} bend {round(100 * c['bend'])} err {c['err']:.3f}")
    R = [r for r in load(d / "routes.jsonl") if r["family"] in ("primacy", "recency")]
    if R:
        by = {}
        for r in R:
            by.setdefault(r["cond"], []).append(r)
        base = by["R1E1F1"]
        fol = follows(base)
        B.append(f"{who} | follows {_pc(fol[0])} all-words {_pc(fol[1])} right {_pm(boot(base, right))} | " + " ".join(f"{s} {_pm(boot_ratio(by[k], base, 2000))}" for k, s in SHORT.items() if k in by))
        E.append(f"{who} | {default(by)}")
        W = {}
        for r in base:
            W.setdefault(r["word"], []).append(right(r))
        C.append(f"{who} | " + " ".join(f"{w.replace('most recent', 'recent')} {round(100 * np.mean(v))}" for w, v in W.items()))
    L = _whole2(load(d / "locate.jsonl"))
    if L:
        by = {c: [r for r in L if r["combo"] == c] for c in ("11", "10", "01", "00", "oo")}
        F.append(f"{who} | n{len({r['cluster'] for r in L})} | " + " | ".join(f"{nm} {_pm(boot_ratio(by[c], by['11'], 2000))} {_signs(by[c], by['11'])}" for c, nm in (("10", "entries-only"), ("01", "state-only"), ("00", "none"), ("oo", "other-past")) if by[c]) + f" | err {max(abs(r['margin'] - r['one_pass']) for r in L if 'one_pass' in r):.3f}")
    P = [r for r in load(d / "apart.jsonl") if r["kind"] == "order"]
    if P:
        for N in sorted({r["n_inputs"] for r in P}):
            g = lambda c, lab=False: boot([r for r in P if r["cond"] == c and r["n_inputs"] == N and r["labelled"] == lab], right)
            D.append(f"{who} N{N} | " + " ".join(f"{s} {_pm(g(k))}" for k, s in {"together": "together", "apart": "apart", "apart + one mark": "one-mark", "apart + counted marks": "counted"}.items() if any(r["cond"] == k for r in P)) + (f" apart-labels {_pm(g('apart', True))}" if any(r["labelled"] and r["cond"] == "apart" for r in P) else ""))
    return A, B, C, D, E, F


def lines(results):
    """One folder that cannot be read never hides the others: it is named at the end, with the reason."""
    parts, bad = [[] for _ in "ABCDEF"], []
    for root in map(Path, results):
        for d in sorted(x for x in root.glob("*/*/*") if x.is_dir()):
            try:
                found = _folder(d)
            except Exception as e:
                bad.append(f"{d}: {type(e).__name__} {str(e)[:80]}")
                continue
            for p, x in zip(parts, found):
                p += x
    A, B, C, D, E, F = parts
    out = []
    for tag, title, ls in (("A", "ALL COMBINATIONS: share of the full reversal per route", A), ("B", "ONE ROUTE AT A TIME: signal left", B), ("C", "RIGHT PER ORDER WORD, ordinary prompt", C), ("D", "READ APART: right on order questions", D),
                           ("E", "THE DEFAULT: first (f), last (l), lean to the later input (D), 100 = usual word use; later = pairs on which both words pick the later input", E), ("F", "WHERE IS THE MARK: signal left, then the two signs", F)):
        if ls:
            out.append(f"== {tag} {title}")
            out += [f"{tag}{i + 1} {x} | {code(f'{tag}{i + 1} {x}')}" for i, x in enumerate(ls)]
    return out + [f"== COULD NOT READ {b}" for b in bad]


def build(results, out="digest.txt"):
    ls = lines(results)
    if not ls:
        raise SystemExit("no finished runs found")
    Path(out).write_text("\n".join(ls) + "\n")
    print("\n".join(ls)); print(f"\nsaved: {out} ({Path(out).stat().st_size} bytes)")


def check(path):
    bad = good = 0
    for ln in Path(path).read_text().splitlines():
        m = re.match(r"^\s*([A-F]\d+ .*) \| ([A-Z]{3})\s*$", ln)
        if m and code(m[1]) != m[2]:
            bad += 1; print("MISTYPED:", ln)
        elif not m and ln.strip() and not ln.startswith("=="):
            bad += 1; print("NOT READ:", ln)
        good += bool(m and code(m[1]) == m[2])
    print(f"{good} line(s) intact" + (f", {bad} to look at again" if bad else ""))
    return int(bad > 0 or not good)
