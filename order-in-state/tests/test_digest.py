"""The digest must survive every state a pod can be in, and the same results must always give the same numbers."""
import itertools, json, re
import numpy as np
from order_in_state import digest

WORDS = {"first": "primacy", "earliest": "primacy", "last": "recency", "later": "recency"}
CONDS = ("R1E1F1", "R0E1F1", "R0E1F0", "R0E0F1", "R0E0F0", "attention cut + routes off", "unrelated input", "transplant carried state")


def write(folder, name, rows, tail=""):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("".join(json.dumps(r) + "\n" for r in rows) + tail)


def routes(pairs, conds=CONDS, old=True):
    """W = 1 and no lean in the usual pass. Marks off: word use 0 and a lean of 1. No fading: a lean of 0.5."""
    lean = {"R0E1F1": 1.0, "R0E1F0": 0.5, "R0E0F1": 1.0, "R0E0F0": 0.4}
    for g, c, (w, fam), f, a in itertools.product(range(pairs), conds, WORDS.items(), (0, 1), (0, 1)):
        d = lean.get(c, 0.0)
        m = (d if fam == "recency" else -d) if c in lean else 1.0
        yield dict(id=f"g{g}/{w}/{f}{a}", cluster=f"g{g}", word=w, family=fam, flip=f, about=a, yes=True, cond=c, margin=m + 0.1 * (-1) ** g)


def four(pairs, cells):
    for g, c, w, f, a in itertools.product(range(pairs), cells, ("first", "last"), (0, 1), (0, 1)):
        yield dict(id=f"g{g}/{w}/{f}{a}", cluster=f"g{g}", word=w, flip=f, about=a, yes=True, combo=c, margin=1.0 if c[0] == "1" else 0.1, **({"one_pass": 1.0} if c == "11" else {}))


def test_known_numbers(tmp_path):
    write(tmp_path / "Qwen3.5-4B/full/docci", "routes.jsonl", routes(20))
    write(tmp_path / "Qwen3.5-4B/full/docci", "locate.jsonl", four(20, ("11", "10", "01", "00")))
    out = "\n".join(digest.lines([tmp_path]))
    assert re.search(r"marks-off f-100\+-\d+ l\+100\+-\d+ D\+100\+-\d+ later100 \| no-fading f-50\+-\d+ l\+50\+-\d+ D\+50\+-\d+ later100", out), out
    assert "entries-only 100+-0" in out and "state-only 10+-0" in out


def test_every_state_of_a_folder(tmp_path):
    full, half = list(routes(20)), list(routes(20))[:-37]
    write(tmp_path / "Qwen3.5-4B/full/docci", "routes.jsonl", half, tail='{"id": "g19/la')            # killed while writing
    write(tmp_path / "Qwen3.5-4B/smoke/docci", "routes.jsonl", routes(2))                              # too few pairs for intervals
    write(tmp_path / "Qwen3.5-9B/full/squad", "routes.jsonl", routes(20, ("R1E1F1", "R0E1F1")))         # the short set of conditions
    write(tmp_path / "Qwen3-VL-4B-Instruct/full/docci", "routes.jsonl", routes(20, ("R1E1F1",)))        # a model without a state
    write(tmp_path / "Qwen3.5-2B/full/docci", "routes.jsonl", [dict(family="primacy")])                 # not a result file at all
    write(tmp_path / "Qwen3.5-2B/full/squad", "routes.jsonl", [])                                       # just started
    (tmp_path / "Olmo-Hybrid-Instruct-DPO-7B/full/mention").mkdir(parents=True)                          # not started
    write(tmp_path / "Olmo-Hybrid-Instruct-DPO-7B/full/squad", "locate.jsonl", four(20, ("11", "10", "01", "00", "oo")))
    out = digest.lines([tmp_path, tmp_path / "missing"])
    text = "\n".join(out)
    assert text.count("COULD NOT READ") == 1 and "Qwen3.5-2B/full/docci" in text
    assert "(smoke)" in text and "too few complete pairs" in text and "Q9B squad" in text and "other-past" in text
    (tmp_path / "d.txt").write_text(text)
