import io, json
import numpy as np, pyarrow as pa, pytest
from PIL import Image
from order_in_state import cache


@pytest.fixture
def home(tmp_path, monkeypatch):
    import huggingface_hub.constants as C
    monkeypatch.setattr(C, "HF_HUB_CACHE", str(tmp_path / "hub")); monkeypatch.setattr(C, "HF_HOME", str(tmp_path)); monkeypatch.delenv("HF_DATASETS_CACHE", raising=False)
    (tmp_path / "hub").mkdir()
    return tmp_path


def jpg(seed):
    b = io.BytesIO(); Image.fromarray(np.random.default_rng(seed).integers(0, 255, (60, 90, 3), dtype=np.uint8)).save(b, "JPEG"); return b.getvalue()


def test_models_are_found_or_named_as_missing(home, monkeypatch):
    s = home / "hub/models--a--b/snapshots/abc"; s.mkdir(parents=True)
    for f in ("config.json", "tokenizer_config.json"):
        (s / f).write_text("{}")
    (s / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=dict(x="1.safetensors", y="2.safetensors"))))
    (s / "1.safetensors").write_text("")
    assert "2.safetensors" in cache.find_model("a/b")[1]
    (s / "2.safetensors").symlink_to(home / "gone")                       # an unfinished download
    assert "2.safetensors" in cache.find_model("a/b")[1]
    (home / "gone").write_text("")
    assert cache.find_model("a/b") == (s, "")                             # found without refs/main
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert cache.resolve("a/b") == str(s)
    with pytest.raises(SystemExit):
        cache.resolve("a/c")


@pytest.mark.parametrize("layout", ["extracted", "arrow bytes", "arrow paths", "folder"])
def test_photographs_come_from_the_cache(home, layout):
    names = [f"test_{i:05d}" for i in range(3)]
    root = home / "data"; (root / "docci").mkdir(parents=True)
    (root / "docci/items.jsonl").write_text("".join(json.dumps(dict(image=n + ".jpg")) + "\n" for n in names))
    d = home / ("mine" if layout == "folder" else "datasets/downloads/extracted/0a1b/images" if layout == "extracted" else "elsewhere"); d.mkdir(parents=True)
    for i, n in enumerate(names):
        (d / f"{n}.jpg").write_bytes(jpg(i))
    if layout.startswith("arrow"):
        a = home / "datasets/google___docci/docci/1.0.0/ff"; a.mkdir(parents=True)
        rows = [dict(image=dict(bytes=jpg(i) if "bytes" in layout else None, path=str(d / f"{n}.jpg")), example_id=n) for i, n in enumerate(names)]
        t = pa.Table.from_pylist(rows, schema=pa.schema([("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])), ("example_id", pa.string())]))
        with pa.OSFile(str(a / "docci-test.arrow"), "wb") as f, pa.ipc.new_stream(f, t.schema) as w:
            w.write_table(t)
    assert cache.photos(root, d if layout == "folder" else None) == 0
    assert Image.open(root / "docci/images/test_00002.jpg").size == (448, 448)
    assert cache.photos(root) == 0                                        # nothing left to do the second time
