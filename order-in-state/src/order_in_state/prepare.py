"""Builds data/ from the official releases. The package ships with data/docci and data/squad already built, so this is
only needed to rebuild them, or to add CLEVR or GQA once those are approved for you.

What is taken, and from where:
  docci  photographs and the FIRST SENTENCE of each human-written description (test split). CC BY 4.0.
         docci_metadata.jsonlines is never read: it holds Google Cloud Vision output.
  squad  Wikipedia paragraphs and crowd-written questions (train split). CC BY-SA 4.0.
  clevr  rendered scenes and their ground-truth object lists (validation split). CC BY 4.0. Rendered with Blender, no AI model.
  gqa    COCO/Flickr photographs and human-corrected scene graphs (validation split). Photographs keep their owners' licences.
No text or image here is written, filtered or labelled by an AI model.
"""
from __future__ import annotations

import io
import json
import random
import re
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

URL = dict(
    docci_text="https://storage.googleapis.com/docci/data/docci_descriptions.jsonlines",
    docci_images="https://storage.googleapis.com/docci/data/docci_images.tar.gz",
    squad="https://huggingface.co/datasets/rajpurkar/squad/resolve/main/plain_text/train-00000-of-00001.parquet",
    clevr="https://dl.fbaipublicfiles.com/clevr/CLEVR_v1.0.zip",
    gqa_images="https://downloads.cs.stanford.edu/nlp/data/gqa/images.zip",
    gqa_graphs="https://downloads.cs.stanford.edu/nlp/data/gqa/sceneGraphs.zip",
)
SIDE = 448


class Remote(io.RawIOBase):
    """A file on a web server, read in pieces, so that a few images can be taken out of a 20 GB zip."""

    def __init__(self, url, block=1 << 20):
        self.url, self.pos, self.block, self.cache = url, 0, block, {}
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}))
        self.size = int(r.headers["Content-Range"].split("/")[-1])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.size)[whence]
        return self.pos

    def _get(self, i):
        if i not in self.cache:
            a, b = i * self.block, min((i + 1) * self.block, self.size) - 1
            for attempt in range(4):
                try:
                    self.cache[i] = urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"}), timeout=60).read()
                    break
                except OSError:
                    if attempt == 3:
                        raise
            for old in list(self.cache)[:-64]:
                del self.cache[old]
        return self.cache[i]

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        out = bytearray()
        while len(out) < n:
            i, o = divmod(self.pos, self.block)
            piece = self._get(i)[o : o + n - len(out)]
            out += piece; self.pos += len(piece)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b)); b[: len(d)] = d
        return len(d)


def square(im: Image.Image) -> Image.Image:
    """Whole picture, padded to a square with grey, so that every image has the same number of tokens."""
    im = im.convert("RGB"); im.thumbnail((SIDE, SIDE), Image.LANCZOS)
    out = Image.new("RGB", (SIDE, SIDE), (128, 128, 128)); out.paste(im, ((SIDE - im.width) // 2, (SIDE - im.height) // 2))
    return out


def first_sentence(t: str) -> str:
    return re.split(r"(?<=[a-z0-9\")][.!?])\s+(?=[A-Z])", " ".join(t.split()))[0].replace('"', "'").rstrip(".")


def _write(folder: Path, rows, note):
    (folder / "items.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (folder / "SOURCE.txt").write_text(note + "\n")
    print(folder, len(rows), "items")


def docci(out: Path, n=900, seed=0, archive=None):
    """Streams the 7 GB archive and keeps only the photographs that are used."""
    f = out / "docci"; (f / "images").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in urllib.request.urlopen(URL["docci_text"]).read().decode().splitlines()]
    rows = [r for r in rows if r["split"] == "test" and 8 <= len(first_sentence(r["description"]).split()) <= 40]
    random.Random(seed).shuffle(rows)
    want = {r["image_file"]: r for r in rows[:n]}
    src = tarfile.open(archive, "r:gz") if archive else tarfile.open(fileobj=urllib.request.urlopen(URL["docci_images"]), mode="r|gz")
    left = set(want)
    for m in src:
        name = m.name.split("/")[-1]
        if name in left:
            square(Image.open(src.extractfile(m))).save(f / "images" / name, quality=90); left.discard(name)
            if not left:
                break
    assert not left, f"{len(left)} images missing"
    _write(f, [dict(id=r["example_id"], image=k, facts=[first_sentence(r["description"])]) for k, r in want.items()],
           "DOCCI (Onoe et al., ECCV 2024), test split, CC BY 4.0, https://google.github.io/docci\nChanges: photographs resized and padded to 448x448; only the first sentence of each description is kept.")


def squad(out: Path, per_title=3, seed=0):
    import pyarrow.parquet as pq
    f = out / "squad"; f.mkdir(parents=True, exist_ok=True)
    t = pq.read_table(io.BytesIO(urllib.request.urlopen(URL["squad"]).read())).to_pylist()
    para = {}
    for r in t:
        p = para.setdefault(r["context"], dict(title=r["title"], text=r["context"], questions=[]))
        p["questions"].append(dict(q=" ".join(r["question"].split()), a=r["answers"]["text"][0], end=r["answers"]["answer_start"][0] + len(r["answers"]["text"][0])))
    by = {}
    for p in para.values():
        if len(p["text"].split()) >= 110:
            by.setdefault(p["title"], []).append(p)
    r, rows = random.Random(seed), []
    for title in sorted(by):
        for j, p in enumerate(r.sample(by[title], min(per_title, len(by[title])))):
            rows.append(dict(id=f"{title}/{j}", title=title, text=p["text"], questions=p["questions"]))
    r.shuffle(rows)
    _write(f, rows, "SQuAD 1.1 (Rajpurkar et al., EMNLP 2016), train split, CC BY-SA 4.0, https://rajpurkar.github.io/SQuAD-explorer\nChanges: a sample of paragraphs with their questions. Models see the first tokens of each paragraph only.")


def clevr(out: Path, n=900, seed=0):
    f = out / "clevr"; (f / "images").mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(io.BufferedReader(Remote(URL["clevr"])))
    scenes = json.loads(z.read("CLEVR_v1.0/scenes/CLEVR_val_scenes.json"))["scenes"]
    random.Random(seed).shuffle(scenes)
    rows = []
    for s in scenes[:n]:
        im = Image.open(io.BytesIO(z.read("CLEVR_v1.0/images/val/" + s["image_filename"]))); name = s["image_filename"].replace(".png", ".jpg")
        square(im).save(f / "images" / name, quality=92)
        rows.append(dict(id=name[:-4], image=name, facts=sorted({f"a {o['size']} {o['color']} {o['material']} {o['shape']}" for o in s["objects"]})))
    _write(f, rows, "CLEVR v1.0 (Johnson et al., CVPR 2017), validation split, CC BY 4.0, https://cs.stanford.edu/people/jcjohns/clevr\nChanges: images padded to 448x448; one phrase per object from the ground-truth scene file.")


def gqa(out: Path, n=900, seed=0):
    f = out / "gqa"; (f / "images").mkdir(parents=True, exist_ok=True)
    g = json.loads(zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL["gqa_graphs"]).read())).read("val_sceneGraphs.json"))
    ids = sorted(g); random.Random(seed).shuffle(ids)
    z = zipfile.ZipFile(io.BufferedReader(Remote(URL["gqa_images"]))); names = set(z.namelist()); rows = []
    for i in ids:
        big = [o["name"] for o in g[i]["objects"].values() if o["w"] * o["h"] > 0.04 * g[i]["width"] * g[i]["height"]]
        if len(set(big)) < 2 or f"images/{i}.jpg" not in names:
            continue
        square(Image.open(io.BytesIO(z.read(f"images/{i}.jpg")))).save(f / "images" / f"{i}.jpg", quality=90)
        rows.append(dict(id=i, image=f"{i}.jpg", facts=sorted(set(big)), absent_check=sorted({o["name"] for o in g[i]["objects"].values()})))
        if len(rows) == n:
            break
    _write(f, rows, "GQA (Hudson and Manning, CVPR 2019), validation split, scene graphs CC BY 4.0, photographs from COCO and Flickr under their owners' licences.\nChanges: images padded to 448x448; one phrase per large object of the scene graph. Scene graphs are not complete.")


def build(names, out="data", archive=None):
    for n in names:
        docci(Path(out), archive=archive) if n == "docci" else dict(squad=squad, clevr=clevr, gqa=gqa)[n](Path(out))
