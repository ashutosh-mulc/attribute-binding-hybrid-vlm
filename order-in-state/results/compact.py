"""Shrinks the per-item files of the 0.8B and 2B runs (Kaggle, 31 Dec) to what the paper needs. Usage: compact.py COMBOS_FOLDER LISTS_FOLDER
combos_H.json: for each pair of inputs, H of 'first' and of 'last' in all 16 combinations of exchanged routes (order SAPQ, 0000 to 1111), and the largest
difference between a combination on one prompt and its complement on the reversed prompt. lists_right.json: right answers by place, inputs computed apart."""
import collections, itertools, json, pathlib, sys
A, B = map(pathlib.Path, sys.argv[1:]); here = pathlib.Path(__file__).parent; S16 = ["".join(x) for x in itertools.product("01", repeat=4)]; out = {}
for m in ("0.8B", "2B"):
    for d in ("docci", "mention", "squad"):
        T = collections.defaultdict(dict)
        for l in open(A / f"Qwen3.5-{m}/full/{d}/combos.jsonl"):
            r = json.loads(l); T[r["cluster"]][r["word"], r["flip"], r["about"], r["combo"]] = r["margin"]
        T = {c: t for c, t in T.items() if len(t) == 128}; neg = lambda k: k.translate(str.maketrans("01", "10"))
        gap = max(abs(t[w, f, a, k] + t[w, 1 - f, a, neg(k)]) for t in T.values() for w in ("first", "last") for f in (0, 1) for a in (0, 1) for k in S16)
        out[f"Q{m} {d}"] = dict(gap=gap, answers=128 * len(T), H=[[[round(sum(t[w, f, a, k] for f in (0, 1) for a in (0, 1)) / 2, 5) for k in S16] for w in ("first", "last")] for t in T.values()])
(here / "combos_H.json").write_text(json.dumps(out, separators=(",", ":")))
out = {}
for m in ("0.8B", "2B"):
    C = collections.defaultdict(list)
    for l in open(B / f"Qwen3.5-{m}/full/docci/apart.jsonl"):
        r = json.loads(l)
        if r["kind"] == "order" and not r["labelled"]: C[r["n_inputs"], r["cond"], r["pos"]].append(r["margin"] > 0)
    out[f"Q{m} docci"] = [[*k, sum(v), len(v)] for k, v in sorted(C.items())]
(here / "lists_right.json").write_text(json.dumps(out))
