# Post hoc, read-only: E014 ColorSwap test on all items vs without the Midjourney-made items.
import json, os, sys, glob
import numpy as np, pyarrow.parquet as pq
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, root + "/code/qwen")
from metrics import decisions, boot
src = {}
for f in sorted(glob.glob(root + "/data/colorswap/data/test-*.parquet")):
    t = pq.read_table(f, columns=["id", "image_source"]); src.update(zip(t["id"].to_pylist(), t["image_source"].to_pylist()))
for p in ("results/qwen/E014/main_08b/g13_summary.json", "results/qwen/E014/main_4b/out/g13_summary.json"):
    j = json.load(open(f"{root}/{p}"))
    missing = [i for i in j["ids"] if i not in src]
    s = np.array([src.get(i, "?") for i in j["ids"]])
    print(j["model"], "ids not found:", len(missing), "midjourney items:", int(np.char.find(s, "midjourney").__ge__(0).sum()))
    for name, m in (("all", np.ones(len(s), bool)), ("no MJ", np.char.find(s, "midjourney") < 0)):
        d = {k: decisions(np.asarray(v)[m]) for k, v in j["scores"].items()}
        x = {k: d[k]["strict"].astype(float) for k in d}
        c = boot(lambda u, r: u.mean() - r.mean(), x["recall|usual"], x["recall|rw"])
        print(f"   {name:5s} n={m.sum()} strict usual {x['recall|usual'].mean():.3f} reset {x['recall|rw'].mean():.3f} cost {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]")
