"""E014 logged breakdown: recall strict accuracy by caption source and image generator (test split)."""
import collections, glob, json, os, sys
import numpy as np
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
import metrics  # noqa: E402

d = json.load(open(sys.argv[1]))
meta = {}
for f in sorted(glob.glob(os.path.join(ROOT, "data/colorswap/data/test-*.parquet"))):
    for r in pq.read_table(f, columns=["id", "caption_source", "image_source"]).to_pylist():
        meta[r["id"]] = r
S = {k: metrics.decisions(np.asarray(d["scores"][k], float))["strict"] for k in
     ("recall|usual", "recall|rw", "recall|sw_other")}
for field in ("caption_source", "image_source"):
    groups = collections.defaultdict(list)
    for i, item in enumerate(d["ids"]):
        groups[meta[item][field]].append(i)
    for g, idx in sorted(groups.items()):
        print(field, g, "n", len(idx), " ".join(f"{k.split('|')[1]} {S[k][idx].mean():.2f}" for k in S))
