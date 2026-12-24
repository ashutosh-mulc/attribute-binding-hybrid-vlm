"""Unused NaturalBench yes/no items for the E022 and E023 test tiers, as a private Kaggle dataset folder. Data only.

    uv run -q --no-project --with pyarrow --with pillow --with numpy -- python scripts/prep_naturalbench_e022.py

Same source, permutation and image handling as scripts/prep_naturalbench.py (E016). e022 = order[1200:1450], the last 250
yes/no items: E016 used order[:600], E020 order[600:900], E021 order[900:1200].
"""
import glob, io, json, os
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, OUT = os.path.join(ROOT, "data/naturalbench"), os.path.join(ROOT, "data/kaggle/ab-nb-e022")
MAX = 448


def png(cell):  # as scripts/prep_naturalbench.py (which runs on import, so it is not imported)
    im = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    im.thumbnail((MAX, MAX), Image.BICUBIC)
    b = io.BytesIO(); im.save(b, format="PNG"); return b.getvalue()


rows = []
for f in sorted(glob.glob(os.path.join(SRC, "data", "train-*.parquet"))):
    rows += [r for r in pq.read_table(f).to_pylist() if r["Question_Type"] == "yes_no"]
rows.sort(key=lambda r: r["Index"])
assert len(rows) == 1450
order = np.random.RandomState(16).permutation(len(rows))
used = json.load(open(os.path.join(ROOT, "experiments/E016-naturalbench/split_indices.json")))
assert [int(rows[i]["Index"]) for i in order[:100]] == used["dev"]
assert [int(rows[i]["Index"]) for i in order[100:600]] == used["test"]
used.update(json.load(open(os.path.join(ROOT, "experiments/E021-state-content/nb_fresh_indices.json"))))
items = [{"index": int(rows[i]["Index"]), "image_0": png(rows[i]["Image_0"]), "image_1": png(rows[i]["Image_1"]),
          "question_0": rows[i]["Question_0"], "question_1": rows[i]["Question_1"], "source": rows[i]["Source"]}
         for i in order[1200:1450]]
ids = [it["index"] for it in items]
assert len(set(ids)) == 250 and not set(ids) & {i for v in used.values() for i in v}
os.makedirs(OUT, exist_ok=True)
pq.write_table(pa.Table.from_pylist(items), os.path.join(OUT, "e022.parquet"))
json.dump({"e022": ids}, open(os.path.join(ROOT, "experiments/E022-phrasings/nb_indices.json"), "w"))
open(os.path.join(OUT, "LICENSE.txt"), "w").write(
    "Subset of NaturalBench (Li et al., NeurIPS 2024; Hugging Face BaiqiL/NaturalBench), yes/no items only, images "
    "shrunk to a longest side of 448 px. NaturalBench is released under the Apache License 2.0 "
    "(https://www.apache.org/licenses/LICENSE-2.0). Its images come from Flickr30K and DOCCI and remain under their "
    "original terms. Private copy for evaluation only.\n")
json.dump({"title": "ab-nb-e022", "id": "ashumulchandani/ab-nb-e022", "licenses": [{"name": "apache-2.0"}]},
          open(os.path.join(OUT, "dataset-metadata.json"), "w"), indent=1)
print("e022", len(items), "items,", round(os.path.getsize(os.path.join(OUT, "e022.parquet")) / 2 ** 20, 1), "MB")
