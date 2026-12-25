"""The E026 items: NaturalBench groups whose two photos come from DOCCI. Data only, no model.

    uv run -q --no-project --with pyarrow --with pillow --with numpy -- python scripts/prep_docci_photos.py

Source: data/naturalbench (BaiqiL/NaturalBench). Only DOCCI-sourced groups are read (CC BY 4.0 photos, the part that
cleared the licence review). A group is two photos and two questions whose answers differ between the photos (800
yes/no groups, 200 two-option groups). Some photos sit in several groups, so groups that share a photo are joined into
one component. Groups are permuted with numpy RandomState(26). gate = the first 20 two-option groups. test = every
other two-option group and the first 420 yes/no groups, leaving out any group in a gate component. Images are shrunk as
in scripts/prep_naturalbench.py (longest side 448 px, bicubic, PNG).
"""
import collections
import glob
import hashlib
import io
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, OUT = os.path.join(ROOT, "data/naturalbench"), os.path.join(ROOT, "data/kaggle/ab-nb-docci")
MAX, N_GATE, N_YESNO = 448, 20, 420


def png(cell):  # as scripts/prep_naturalbench.py (which runs on import, so it is not imported)
    im = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    im.thumbnail((MAX, MAX), Image.BICUBIC)
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


rows = []
for f in sorted(glob.glob(os.path.join(SRC, "data", "train-*.parquet"))):
    rows += [r for r in pq.read_table(f).to_pylist() if r["Source"] == "DOCCI"]
rows.sort(key=lambda r: r["Index"])
assert collections.Counter(r["Question_Type"] for r in rows) == {"yes_no": 800, "multiple_choice": 200}
for r in rows:  # the two photos always give different answers, which is what makes a "wrong photo" answer defined
    pair = ("Yes", "No") if r["Question_Type"] == "yes_no" else ("A", "B")
    got = (r["Image_0_Question_0"], r["Image_1_Question_0"], r["Image_0_Question_1"], r["Image_1_Question_1"])
    assert got == (pair[0], pair[1], pair[1], pair[0]), (r["Index"], got)

photo = [[hashlib.sha1(r[f"Image_{s}"]["bytes"]).hexdigest()[:16] for s in (0, 1)] for r in rows]
parent = list(range(len(rows)))


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


first = {}
for i, hashes in enumerate(photo):
    for h in hashes:
        if h in first:
            parent[find(i)] = find(first[h])
        else:
            first[h] = i
comp = [int(rows[find(i)]["Index"]) for i in range(len(rows))]

order = np.random.RandomState(26).permutation(len(rows))
mc = [i for i in order if rows[i]["Question_Type"] == "multiple_choice"]
gate = mc[:N_GATE]
taken = {comp[i] for i in gate}
test = [i for i in mc[N_GATE:] if comp[i] not in taken]
test += [i for i in order if rows[i]["Question_Type"] == "yes_no" and comp[i] not in taken][:N_YESNO]

os.makedirs(OUT, exist_ok=True)
index = {}
for name, idx in (("docci_gate", gate), ("docci_test", test)):
    items = [{"group": int(rows[i]["Index"]), "kind": rows[i]["Question_Type"], "component": comp[i],
              "photo_0": photo[i][0], "photo_1": photo[i][1],
              "image_0": png(rows[i]["Image_0"]), "image_1": png(rows[i]["Image_1"]),
              "question_0": rows[i]["Question_0"], "question_1": rows[i]["Question_1"],
              **{f"answer_{x}{j}": rows[i][f"Image_{x}_Question_{j}"] for x in (0, 1) for j in (0, 1)}}
             for i in idx]
    pq.write_table(pa.Table.from_pylist(items), os.path.join(OUT, f"{name}.parquet"))
    index[name] = [it["group"] for it in items]
    print(name, len(items), "groups", dict(collections.Counter(it["kind"] for it in items)))
assert not set(index["docci_gate"]) & set(index["docci_test"])
exp = os.path.join(ROOT, "experiments/E026-wrong-picture")
os.makedirs(exp, exist_ok=True)
json.dump(index, open(os.path.join(exp, "group_indices.json"), "w"))
open(os.path.join(OUT, "LICENSE.txt"), "w").write(
    "DOCCI-sourced groups of NaturalBench (Li et al., NeurIPS 2024; Hugging Face BaiqiL/NaturalBench), images shrunk to a "
    "longest side of 448 px. NaturalBench is released under the Apache License 2.0. The photos are from DOCCI "
    "(CC BY 4.0). Copy for evaluation only.\n")
