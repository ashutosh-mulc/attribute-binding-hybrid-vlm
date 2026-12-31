"""Finds models and photographs that are already on this machine. Nothing here ever downloads."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path


def hubs():
    """The machine's cache first, then the models/ folder that run.sh of the first version filled."""
    from huggingface_hub.constants import HF_HUB_CACHE
    return [d for d in (Path(HF_HUB_CACHE), Path(__file__).resolve().parents[2] / "models" / "hub") if d.is_dir()]


def _where():
    return " and ".join(map(str, hubs())) or "no cache folder; set HF_HOME"


def _missing(folder: Path):
    """What a snapshot lacks, or an empty list. Links to files that were never finished count as missing."""
    lacks = [f for f in ("config.json", "tokenizer_config.json") if not (folder / f).exists()]
    index = folder / "model.safetensors.index.json"
    if index.exists():
        lacks += [f for f in sorted(set(json.loads(index.read_text())["weight_map"].values())) if not (folder / f).exists()]
    elif not (folder / "model.safetensors").exists():
        lacks.append("weights")
    return lacks


def find_model(name):
    """(folder, problem). The version that 'main' points to if it is complete, else any complete one, newest first."""
    if Path(name).is_dir():
        return Path(name), ", ".join(_missing(Path(name)))
    snaps = []
    for root in (h / ("models--" + name.replace("/", "--")) for h in hubs()):
        ref = root / "refs" / "main"
        snaps += [root / "snapshots" / ref.read_text().strip()] if ref.exists() else []
        snaps += sorted((root / "snapshots").glob("*"), key=lambda p: -p.stat().st_mtime) if (root / "snapshots").exists() else []
    snaps = [s for s in dict.fromkeys(snaps) if s.is_dir()]
    for s in snaps:
        if not _missing(s):
            return s, ""
    return None, f"incomplete, lacks {', '.join(_missing(snaps[0])[:3])}" if snaps else "not in the cache"


def resolve(name):
    """What to hand to from_pretrained: the cached folder if there is one, else the name (which downloads, if that is allowed)."""
    folder, problem = find_model(name)
    if folder is not None and not problem:
        return str(folder)
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise SystemExit(f"{name}: {problem} (looked in {_where()}). Set HF_HOME to the right cache, or allow the download with DOWNLOAD=1.")
    return name


def _docci_files(names, extra=None):
    """name -> function that opens the original photograph. Knows how `datasets` stores google/docci, and plain folders."""
    from huggingface_hub.constants import HF_HOME
    data = Path(os.environ.get("HF_DATASETS_CACHE", Path(HF_HOME) / "datasets"))
    got, left = {}, set(names)
    folders = [Path(extra)] if extra else []
    folders += [d for pat in ("downloads/extracted/*/images", "downloads/extracted/*/docci_images", "downloads/extracted/*") for d in data.glob(pat)]
    for d in folders:
        for sub in (d, d / "images"):
            for n in [n for n in left if (sub / n).is_file()]:
                got[n] = lambda p=sub / n: open(p, "rb"); left.discard(n)
        if not left:
            return got
    tables = [p for d in (data, *hubs()) for pat in ("*docci*/**/*test*.arrow", "*docci*/**/*test*.parquet") for p in d.glob(pat) if "qual_test" not in p.name and "aar" not in str(p).lower()]
    for p in tables:
        for row in _rows(p):
            im = row.get("image") or {}
            n = (row.get("example_id") or Path(im.get("path") or "").stem) + ".jpg"
            if n in left:
                if im.get("bytes"):
                    got[n] = lambda b=im["bytes"]: io.BytesIO(b); left.discard(n)
                elif im.get("path") and Path(im["path"]).is_file():
                    got[n] = lambda q=im["path"]: open(q, "rb"); left.discard(n)
            if not left:
                return got
    return got


def _rows(p):
    import pyarrow as pa, pyarrow.parquet as pq
    if p.suffix == ".parquet":
        for b in pq.ParquetFile(p).iter_batches(64):
            yield from b.to_pylist()
    else:
        with pa.memory_map(str(p)) as src:
            for b in pa.ipc.open_stream(src):
                for s in range(0, len(b), 64):
                    yield from b.slice(s, 64).to_pylist()


def photos(root="data", extra=None):
    """Makes the small 448 px copies (50 MB) from the originals in the cache. Returns how many are still missing."""
    from PIL import Image
    from .prepare import square
    f = Path(root) / "docci"
    names = [json.loads(x)["image"] for x in (f / "items.jsonl").read_text().splitlines()]
    (f / "images").mkdir(exist_ok=True)
    need = [n for n in names if not (f / "images" / n).exists()]
    if need:
        got = _docci_files(need, extra)
        for n, o in got.items():
            with o() as h:
                square(Image.open(h)).save(f / "images" / f".{n}", format="JPEG", quality=90)
            (f / "images" / f".{n}").rename(f / "images" / n)
        need = [n for n in need if n not in got]
        print(f"DOCCI photographs: {len(got)} taken from the cache")
    print(f"DOCCI photographs: {len(names) - len(need)} of {len(names)} ready")
    return len(need)


def show(models):
    print(f"reading models from {_where()}")
    bad = []
    for m in models:
        s, problem = find_model(m)
        print(f"  {'MISSING' if problem else 'ok     '} {m}  {problem or 'version ' + s.name[:10]}")
        bad += [m] if problem else []
    return bad
