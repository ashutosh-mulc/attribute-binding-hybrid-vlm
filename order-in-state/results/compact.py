"""Shrinks the per-item files of the runs to what the paper needs. Usage: compact.py KAGGLE_COMBOS PER_ITEM
KAGGLE_COMBOS: folder with Qwen3.5-{0.8B,2B}/full/*/combos.jsonl (T4). PER_ITEM: folder with results_combos (A6000 and H100) and results (H100).
combos_H.json: per model and data, for each pair of inputs, H of 'first' and of 'last' in every combination of exchanged routes (order SAPQ, '-' where a model lacks
the route), and the largest difference between a combination on one prompt and its complement on the reversed prompt.
lists_right.json: right answers by place for photographs computed apart, H100 run of all four sizes."""
import collections, json, pathlib, sys
A, B = map(pathlib.Path, sys.argv[1:]); here = pathlib.Path(__file__).parent; neg = lambda k: k.translate(str.maketrans("01", "10")); out = {}
SRC = {"Q0.8B": A / "Qwen3.5-0.8B", "Q2B": A / "Qwen3.5-2B", "Q4B": B / "results_combos/Qwen3.5-4B", "Q9B": B / "results_combos/Qwen3.5-9B", "Olmo7B": B / "results_combos/Olmo-Hybrid-Instruct-DPO-7B", "VL4B": B / "results_combos/Qwen3-VL-4B-Instruct"}
for m, p in SRC.items():
    for d in ("docci", "mention", "squad"):
        f = p / f"full/{d}/combos.jsonl"
        if not f.exists(): continue
        T = collections.defaultdict(dict)
        for l in open(f): r = json.loads(l); T[r["cluster"]][r["word"], r["flip"], r["about"], r["combo"]] = r["margin"]
        co = sorted({k[3] for t in T.values() for k in t}); T = {c: t for c, t in T.items() if len(t) == 8 * len(co)}
        gap = max(abs(t[w, x, a, k] + t[w, 1 - x, a, neg(k)]) for t in T.values() for w in ("first", "last") for x in (0, 1) for a in (0, 1) for k in co)
        out[f"{m} {d}"] = dict(gap=gap, combos=co, H=[[[round(sum(t[w, x, a, k] for x in (0, 1) for a in (0, 1)) / 2, 5) for k in co] for w in ("first", "last")] for t in T.values()])
(here / "combos_H.json").write_text(json.dumps(out, separators=(",", ":"))); out = {}
for m in ("0.8B", "2B", "4B", "9B"):
    C = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(B / f"results/Qwen3.5-{m}/full/docci/apart.jsonl"):
        r = json.loads(l)
        if r["kind"] == "order" and not r["labelled"] and r["cond"] in ("apart + one mark", "apart + counted marks"): C[r["n_inputs"], r["cond"], r["pos"]][r["cluster"]].append(r["margin"] > 0)
    out[f"Q{m} docci"] = [[*k, {g: [sum(v), len(v)] for g, v in c.items()}] for k, c in sorted(C.items())]
(here / "lists_right.json").write_text(json.dumps(out, separators=(",", ":")))
