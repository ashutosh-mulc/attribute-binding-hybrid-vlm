"""Download and rebuild the evaluation data on a new machine, then check it. Data only, no model.

    uv run python scripts/setup_data.py            # download, build, check (about 1.2 GB down, 0.9 GB built)
    uv run python scripts/setup_data.py --check    # only compare what is on disk with the manifest

Sources are pinned to a Hugging Face commit and to the sha256 of each file. The prepared folders come from the
prep_*.py scripts. The check compares the content of every item (text and decoded pixels) with
experiments/data_manifest.json, so it does not depend on how a library version compresses PNG or parquet.
Nothing under data/ is committed. ColorSwap is left out on purpose: it is not approved for use (DECISIONS D23).
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.request

import pyarrow.parquet as pq
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "experiments", "data_manifest.json")
HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
NB, NB_REV = "BaiqiL/NaturalBench", "ba41a7d564877a9b64c094b08015ca493cc3e54b"
SQ, SQ_REV = "rajpurkar/squad", "7b6d24c440a36b6815f21b70d25016731768db1f"
SOURCES = [  # local path, repo, revision, path in the repo, sha256
    ("data/naturalbench/data/train-00000-of-00003.parquet", NB, NB_REV, "data/train-00000-of-00003.parquet",
     "842582e7016880744d0eaef0358370fad431e29a3a9bbd3a7d2a13b0b5caaa27"),
    ("data/naturalbench/data/train-00001-of-00003.parquet", NB, NB_REV, "data/train-00001-of-00003.parquet",
     "b6a963572f641f09fdfc4546c3a9368139b50d8f8508e84f2ad513bd958fe384"),
    ("data/naturalbench/data/train-00002-of-00003.parquet", NB, NB_REV, "data/train-00002-of-00003.parquet",
     "9504a8f00fff8acb9253d50eadd2c811245151344dee98b7283d6daeec81de06"),
    ("data/squad/validation.parquet", SQ, SQ_REV, "plain_text/validation-00000-of-00001.parquet",
     "8c6646d36bd5a95061e076788cf3161d11f6f3e7d625dac7a83bbed0a49f69f7"),
]
PREP = ["prep_naturalbench.py", "prep_naturalbench_fresh.py", "prep_naturalbench_e022.py", "prep_squad_pairs.py",
        "prep_docci_photos.py"]
BUILT = ["ab-naturalbench-yn/dev", "ab-naturalbench-yn/test", "ab-nb-fresh/e020", "ab-nb-fresh/e021",
         "ab-nb-e022/e022", "ab-squad-pairs/squad_gate", "ab-squad-pairs/squad_test",
         "ab-nb-docci/docci_gate", "ab-nb-docci/docci_test"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def content(path):
    """Item count and a hash over every field, with images decoded to pixels."""
    rows, h = pq.read_table(path).to_pylist(), hashlib.sha256()
    for r in rows:
        for k in sorted(r):
            h.update(k.encode() + b"\0")
            if isinstance(r[k], bytes):
                im = Image.open(io.BytesIO(r[k])).convert("RGB")
                h.update(repr(im.size).encode() + im.tobytes())
            else:
                h.update(repr(r[k]).encode() + b"\0")
    return {"items": len(rows), "content_sha256": h.hexdigest()}


def download():
    for local, repo, rev, path, want in SOURCES:
        dst = os.path.join(ROOT, local)
        if os.path.exists(dst) and sha256(dst) == want:
            print("have", local)
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print("downloading", local, flush=True)
        part = dst + ".part"
        with urllib.request.urlopen(HF.format(repo=repo, rev=rev, path=path)) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        got = sha256(part)
        if got != want:
            sys.exit(f"{local}: sha256 {got}, expected {want}")
        os.replace(part, dst)


def built():
    out = {}
    for name in BUILT:
        path = os.path.join(ROOT, "data", "kaggle", name + ".parquet")
        out[name] = content(path) if os.path.exists(path) else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="do not download or build")
    ap.add_argument("--write-manifest", action="store_true", help="record what is on disk as the reference")
    a = ap.parse_args()
    if a.write_manifest:
        json.dump(built(), open(MANIFEST, "w"), indent=1)
        sys.exit(f"wrote {MANIFEST}")
    if not a.check:
        download()
        for script in PREP:
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script)], check=True, cwd=ROOT)
    want, got, bad = json.load(open(MANIFEST)), built(), 0
    for name in BUILT:
        ok = got[name] == want[name]
        bad += not ok
        print("ok      " if ok else "MISSING " if got[name] is None else "DIFFERS ", name, want[name]["items"], "items")
    if bad:
        sys.exit(f"{bad} of {len(BUILT)} files do not match experiments/data_manifest.json")
    print("all data matches the manifest")


if __name__ == "__main__":
    main()
