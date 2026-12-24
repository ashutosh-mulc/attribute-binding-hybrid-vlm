"""Pairs of SQuAD paragraphs for E024, as a private Kaggle dataset folder. Data only, no model.

    uv run -q --no-project --with pyarrow --with numpy -- python scripts/prep_squad_pairs.py

Source: rajpurkar/squad on Hugging Face (SQuAD v1.1 validation split, CC BY-SA 4.0), downloaded to data/squad/.
An item is two paragraphs from different articles, each with a phrase (an answer of one of its questions) that occurs in
it and not in the other. Paragraphs of 60 to 200 words, each used at most once. Contexts are permuted with numpy
RandomState(24) and paired greedily; gate = the first 30 items, test = the next 300.
"""
import json
import os
import re
import urllib.request

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, OUT = os.path.join(ROOT, "data/squad"), os.path.join(ROOT, "data/kaggle/ab-squad-pairs")
URL = "https://huggingface.co/datasets/rajpurkar/squad/resolve/main/plain_text/validation-00000-of-00001.parquet"
N_GATE, N_TEST = 30, 300


def phrases(rows):
    """Answer strings that name something: 3 to 40 characters, at most 5 words, with a capital or a digit, no quotes."""
    out = []
    for r in rows:
        for a in r["answers"]["text"]:
            a = a.strip()
            if (3 <= len(a) <= 40 and len(a.split()) <= 5 and re.search(r"[A-Z0-9]", a) and '"' not in a
                    and "\n" not in a and a not in out):
                out.append(a)
    return out


def occurs(phrase, text):
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.IGNORECASE) is not None


def main():
    os.makedirs(SRC, exist_ok=True)
    path = os.path.join(SRC, "validation.parquet")
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL, path)
    by_context = {}
    for r in pq.read_table(path).to_pylist():
        by_context.setdefault(r["context"], []).append(r)
    contexts = sorted(c for c in by_context if 60 <= len(c.split()) <= 200)
    order = [contexts[i] for i in np.random.RandomState(24).permutation(len(contexts))]
    used, items = set(), []
    for i, a in enumerate(order):
        if len(items) == N_GATE + N_TEST:
            break
        if a in used:
            continue
        for b in order[i + 1:]:
            if b in used or by_context[b][0]["title"] == by_context[a][0]["title"]:
                continue
            ea = next((p for p in phrases(by_context[a]) if occurs(p, a) and not occurs(p, b)), None)
            eb = next((p for p in phrases(by_context[b]) if occurs(p, b) and not occurs(p, a)), None)
            if ea is None:
                break  # paragraph a has no usable phrase against this partner; skip it
            if eb is None or ea.lower() in eb.lower() or eb.lower() in ea.lower():
                continue
            used.update((a, b))
            items.append({"index": len(items), "passage_0": a, "passage_1": b, "phrase_0": ea, "phrase_1": eb,
                          "title_0": by_context[a][0]["title"], "title_1": by_context[b][0]["title"],
                          "qid_0": by_context[a][0]["id"], "qid_1": by_context[b][0]["id"]})
            break
    assert len(items) == N_GATE + N_TEST, len(items)
    for it in items:
        assert occurs(it["phrase_0"], it["passage_0"]) and not occurs(it["phrase_0"], it["passage_1"])
        assert occurs(it["phrase_1"], it["passage_1"]) and not occurs(it["phrase_1"], it["passage_0"])
        assert it["title_0"] != it["title_1"]
    assert len({it[k] for it in items for k in ("passage_0", "passage_1")}) == 2 * len(items)
    os.makedirs(OUT, exist_ok=True)
    for split, part in (("squad_gate", items[:N_GATE]), ("squad_test", items[N_GATE:])):
        pq.write_table(pa.Table.from_pylist(part), os.path.join(OUT, f"{split}.parquet"))
    os.makedirs(os.path.join(ROOT, "experiments/E024-documents"), exist_ok=True)
    json.dump({s: [[it["qid_0"], it["qid_1"]] for it in part] for s, part in
               (("gate", items[:N_GATE]), ("test", items[N_GATE:]))},
              open(os.path.join(ROOT, "experiments/E024-documents/items.json"), "w"))
    open(os.path.join(OUT, "LICENSE.txt"), "w").write(
        "Paragraph pairs from SQuAD v1.1 (Rajpurkar et al., 2016; Hugging Face rajpurkar/squad), validation split. "
        "SQuAD is released under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/); its paragraphs come "
        "from Wikipedia. Changes: paragraphs paired and one answer phrase chosen for each. Private copy for evaluation.\n")
    json.dump({"title": "ab-squad-pairs", "id": "ashumulchandani/ab-squad-pairs", "licenses": [{"name": "CC-BY-SA-4.0"}]},
              open(os.path.join(OUT, "dataset-metadata.json"), "w"), indent=1)
    words = [len(it[k].split()) for it in items for k in ("passage_0", "passage_1")]
    print("items", len(items), "words per passage", min(words), int(np.median(words)), max(words))
    for it in items[:3]:
        print(it["title_0"], "|", it["phrase_0"], "||", it["title_1"], "|", it["phrase_1"])


if __name__ == "__main__":
    main()
