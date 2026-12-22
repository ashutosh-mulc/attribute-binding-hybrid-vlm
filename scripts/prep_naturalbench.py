"""Build the E016 NaturalBench subset (yes/no items only) as a private Kaggle dataset folder. Data only, no model.

    uv run -q --no-project --with pyarrow --with pillow --with numpy -- python scripts/prep_naturalbench.py

Source: data/naturalbench (BaiqiL/NaturalBench, Apache-2.0). Yes/no items (1,450) are permuted with
numpy RandomState(16); dev = first 100, test = next 500, the rest unused. Images are shrunk with their aspect ratio kept
(longest side 448 px, bicubic) and stored as PNG.
"""
import glob, io, json, os
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, OUT = os.path.join(ROOT, "data/naturalbench"), os.path.join(ROOT, "data/kaggle/ab-naturalbench-yn")
MAX = 448


def png(cell):
    im = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    im.thumbnail((MAX, MAX), Image.BICUBIC)
    b = io.BytesIO(); im.save(b, format="PNG"); return b.getvalue()


rows = []
for f in sorted(glob.glob(os.path.join(SRC, "data", "train-*.parquet"))):
    rows += [r for r in pq.read_table(f).to_pylist() if r["Question_Type"] == "yes_no"]
rows.sort(key=lambda r: r["Index"])
assert len(rows) == 1450
for r in rows:
    assert (r["Image_0_Question_0"], r["Image_1_Question_0"], r["Image_0_Question_1"], r["Image_1_Question_1"]) == ("Yes", "No", "No", "Yes")
order = np.random.RandomState(16).permutation(len(rows))
os.makedirs(OUT, exist_ok=True)
for split, idx in (("dev", order[:100]), ("test", order[100:600])):
    items = [{"index": int(rows[i]["Index"]), "image_0": png(rows[i]["Image_0"]), "image_1": png(rows[i]["Image_1"]),
              "question_0": rows[i]["Question_0"], "question_1": rows[i]["Question_1"], "source": rows[i]["Source"]}
             for i in idx]
    pq.write_table(pa.Table.from_pylist(items), os.path.join(OUT, f"{split}.parquet"))
    print(split, len(items), "items")
json.dump({"dev": [int(rows[i]["Index"]) for i in order[:100]], "test": [int(rows[i]["Index"]) for i in order[100:600]]},
          open(os.path.join(ROOT, "experiments/E016-naturalbench/split_indices.json"), "w"))
open(os.path.join(OUT, "LICENSE.txt"), "w").write(
    "Subset of NaturalBench (Li et al., NeurIPS 2024; Hugging Face BaiqiL/NaturalBench), yes/no items only, images "
    "shrunk to a longest side of 448 px. NaturalBench is released under the Apache License 2.0 "
    "(https://www.apache.org/licenses/LICENSE-2.0). Its images come from Flickr30K and DOCCI and remain under their "
    "original terms. Private copy for evaluation only.\n")
