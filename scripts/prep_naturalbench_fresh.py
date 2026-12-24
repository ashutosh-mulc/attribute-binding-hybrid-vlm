"""Fresh NaturalBench yes/no items for the E020 and E021 test tiers, as a private Kaggle dataset folder. Data only.

    uv run -q --no-project --with pyarrow --with pillow --with numpy -- python scripts/prep_naturalbench_fresh.py

Same source, permutation and image handling as scripts/prep_naturalbench.py (E016). e020 = order[600:900],
e021 = order[900:1200]. Neither range has been scored before (E016 used order[:600]).
"""
import glob, io, json, os
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, OUT = os.path.join(ROOT, "data/naturalbench"), os.path.join(ROOT, "data/kaggle/ab-nb-fresh")
MAX = 448


def png(cell):  # as scripts/prep_naturalbench.py (which runs on import, so it is not imported)
    im = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    im.thumbnail((MAX, MAX), Image.BICUBIC)
    b = io.BytesIO(); im.save(b, format="PNG"); return b.getvalue()

rows = []
for f in sorted(glob.glob(os.path.join(SRC, "data", "train-*.parquet"))):
    rows += [r for r in pq.read_table(f).to_pylist() if r["Question_Type"] == "yes_no"]
rows.sort(key=lambda r: r["Index"])
order = np.random.RandomState(16).permutation(len(rows))
used = json.load(open(os.path.join(ROOT, "experiments/E016-naturalbench/split_indices.json")))
assert [int(rows[i]["Index"]) for i in order[:100]] == used["dev"]
assert [int(rows[i]["Index"]) for i in order[100:600]] == used["test"]
os.makedirs(OUT, exist_ok=True)
out_ids = {}
for name, idx in (("e020", order[600:900]), ("e021", order[900:1200])):
    items = [{"index": int(rows[i]["Index"]), "image_0": png(rows[i]["Image_0"]), "image_1": png(rows[i]["Image_1"]),
              "question_0": rows[i]["Question_0"], "question_1": rows[i]["Question_1"], "source": rows[i]["Source"]}
             for i in idx]
    pq.write_table(pa.Table.from_pylist(items), os.path.join(OUT, f"{name}.parquet"))
    out_ids[name] = [it["index"] for it in items]
    print(name, len(items), "items")
assert not (set(out_ids["e020"]) | set(out_ids["e021"])) & (set(used["dev"]) | set(used["test"]))
assert not set(out_ids["e020"]) & set(out_ids["e021"])
json.dump(out_ids, open(os.path.join(ROOT, "experiments/E021-state-content/nb_fresh_indices.json"), "w"))
open(os.path.join(OUT, "LICENSE.txt"), "w").write(
    "Subset of NaturalBench (Li et al., NeurIPS 2024; Hugging Face BaiqiL/NaturalBench), yes/no items only, images "
    "shrunk to a longest side of 448 px. NaturalBench is released under the Apache License 2.0 "
    "(https://www.apache.org/licenses/LICENSE-2.0). Its images come from Flickr30K and DOCCI and remain under their "
    "original terms. Private copy for evaluation only.\n")
json.dump({"title": "ab-nb-fresh", "id": "ashumulchandani/ab-nb-fresh", "licenses": [{"name": "apache-2.0"}]},
          open(os.path.join(OUT, "dataset-metadata.json"), "w"), indent=1)
