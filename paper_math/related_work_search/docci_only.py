"""Post hoc and read-only: NaturalBench results on all items against the DOCCI-labelled items only (CC BY 4.0).

Run from anywhere:
    uv run -q --no-project --with numpy --with pyarrow -- python paper_v4_math/related_work_search/docci_only.py
Reads stored per-item scores of E016 and of the math paper's S-natural runs. Writes nothing.
"""
import glob
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code/qwen"))
from metrics import boot, contrasts, decisions  # noqa: E402

source = {}
for f in sorted(glob.glob(os.path.join(ROOT, "data/naturalbench/data/train-*.parquet"))):
    t = pq.read_table(f, columns=["Index", "Source"])
    source.update(zip(t["Index"].to_pylist(), t["Source"].to_pylist()))


def ci(stat, *a):
    return "%.3f [%.3f, %.3f]" % boot(stat, *a)


print("E016, first-photo pairing, usual against reset")
for tag in ("main_08b", "main_4b"):
    j = json.load(open(os.path.join(ROOT, f"results/qwen/E016/{tag}/out/g16_summary.json")))
    src = np.array(j["sources"])
    for name, m in (("all", np.ones(len(src), bool)), ("DOCCI", src == "DOCCI")):
        p = {k: decisions(np.asarray(v)[m])["pairing"].astype(float) for k, v in j["scores"].items()}
        diff = lambda a, b: ci(lambda x, y: x.mean() - y.mean(), p[a], p[b])  # noqa: E731
        print(f"  {j['model']} {name:5s} n={m.sum()} usual {p['recall|usual'].mean():.3f} reset {p['recall|rw'].mean():.3f}"
              f" cost {diff('recall|usual', 'recall|rw')} | other state {diff('recall|usual', 'recall|sw_other')}"
              f" | unrelated earlier photo {diff('alone', 'harm|usual')}")

print("Math paper S-natural, share of the usual-minus-reset first-image contrast")
for tag in ("SN08", "SN4"):
    j = json.load(open(os.path.join(ROOT, f"paper_v4_math/experiments/results/S/{tag}/s_summary.json")))
    src = np.array([source[i] for i in j["ids"]])
    for name, m in (("all", np.ones(len(src), bool)), ("DOCCI", src == "DOCCI")):
        H = {k: contrasts(np.asarray(v)[m])[0] for k, v in j["scores"].items()}
        share = lambda x: ci(lambda a, r, u: np.mean(a - r) / np.mean(u - r), H[f"recall|{x}"], H["recall|rw"],  # noqa: E731
                             H["recall|usual"])
        print(f"  {j['model']} {name:5s} n={m.sum()} attention entries {share('K')} states {share('S')}")
