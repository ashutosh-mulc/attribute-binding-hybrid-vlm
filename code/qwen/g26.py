"""E026: in normal reading of several photos, does the model answer from the wrong one? (experiments/E026-wrong-picture)

No edit of the model: plain forward passes. A group has two photos (the target and its partner, the "lure") and two
questions that the two photos answer differently, so the lure's answer is exactly the wrong one. Each target-question
pair is asked alone, and among N = 2 or 5 photos, once with the lure shown and once with an unrelated photo (the
"control") in the lure's place. Fillers are unrelated photos. The same trials run in two formats: "label" (the chat
template writes "Picture k: " before each photo and the question names Picture k) and "ordinal" (no labels, the question
says the first / ... / fifth image).

Works for Qwen3.5 and Qwen3-VL (any AutoModelForImageTextToText with these chat-template switches).
"""
import argparse
import glob
import gzip
import hashlib
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

ORD = ["first", "second", "third", "fourth", "fifth"]
FORMATS = ("label", "ordinal")
SIZES = (2, 5)
SEED = 26


def plan(items):
    """Every trial, in a fixed order. A slot is (item number, side). t_pos = the asked photo's place, o_pos = the
    place of the lure or control."""
    pool = [(i, s) for i in range(len(items)) for s in (0, 1)]
    for i, it in enumerate(items):
        for x in (0, 1):
            for j in (0, 1):
                rng = np.random.RandomState([SEED, it["group"], x, j])
                others, seen = [], {it["photo_0"], it["photo_1"]}
                while len(others) < 1 + max(SIZES) - 2:  # one control and the fillers of the largest size
                    k, s = pool[rng.randint(len(pool))]
                    h = items[k][f"photo_{s}"]
                    if items[k]["component"] != it["component"] and h not in seen:
                        others.append((k, s))
                        seen.add(h)
                control, fillers = others[0], others[1:]
                base = {"item": i, "x": x, "j": j}
                yield {**base, "n": 1, "order": 0, "arm": "alone", "slots": [(i, x)], "t_pos": 0, "o_pos": None}
                a, b = sorted(int(v) for v in rng.choice(max(SIZES), 2, replace=False))
                for n, places in ((2, [(0, 1), (1, 0)]), (5, [(a, b), (b, a)])):
                    for order, (t, o) in enumerate(places):
                        for arm, other in (("lure", (i, 1 - x)), ("control", control)):
                            rest = iter(fillers)
                            slots = [(i, x) if p == t else other if p == o else next(rest) for p in range(n)]
                            yield {**base, "n": n, "order": order, "arm": arm, "slots": slots, "t_pos": t, "o_pos": o}


def question_text(it, j, fmt, t_pos):
    q = it[f"question_{j}"]
    where = f"Picture {t_pos + 1}" if fmt == "label" else f"the {ORD[t_pos]} image"
    tail = " Please answer yes or no." if it["kind"] == "yes_no" else "\nPlease answer with the option letter only."
    return f"Answer about {where} only. {q}{tail}"


def main():
    import pyarrow.parquet as pq
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    import harness as hz

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--revision", default=None, help="Hugging Face commit to load")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--split", default="gate", choices=["gate", "test"])
    ap.add_argument("--limit", type=int, default=0, help="first N groups only (code checks)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.data, "**", f"docci_{a.split}.parquet"), recursive=True))
    assert len(files) == 1, files
    items = pq.read_table(files[0]).to_pylist()
    images = {(i, s): Image.open(io.BytesIO(it[f"image_{s}"])).convert("RGB")
              for i, it in enumerate(items) for s in (0, 1)}
    if a.limit:
        items = items[:a.limit]  # the pool of controls and fillers shrinks with it

    proc = AutoProcessor.from_pretrained(a.model, revision=a.revision)
    model = AutoModelForImageTextToText.from_pretrained(a.model, revision=a.revision, dtype=getattr(torch, a.dtype),
                                                        attn_implementation="sdpa").to(a.device).eval()
    start_id = model.config.vision_start_token_id
    ids = {}
    for w in ("Yes", "No", "A", "B"):
        t = proc.tokenizer.encode(w, add_special_tokens=False)
        assert len(t) == 1, (w, t)
        ids[w] = t[0]

    @torch.no_grad()
    def forward(tr, fmt):
        it = items[tr["item"]]
        content = [{"type": "image"} for _ in tr["slots"]] + [
            {"type": "text", "text": question_text(it, tr["j"], fmt, tr["t_pos"])}]
        text = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False,
                                        add_vision_id=fmt == "label")
        assert text.count("Picture 1: <|vision_start|>") == (fmt == "label"), text
        assert not text.endswith("<think>\n"), "the template opens a reasoning block, so the first token is no answer"
        enc = proc(text=[text], images=[images[s] for s in tr["slots"]], return_tensors="pt")
        enc = {k: v.to(a.device) for k, v in enc.items()}
        assert int((enc["input_ids"] == start_id).sum()) == len(tr["slots"])
        logits = model(**enc, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        yes, no = ("Yes", "No") if it["kind"] == "yes_no" else ("A", "B")
        p = logits.softmax(-1)
        return (float(logits[ids[yes]] - logits[ids[no]]), float(p[ids[yes]] + p[ids[no]]),
                int((enc["input_ids"] == model.config.image_token_id).sum()))

    trials = [(tr, fmt) for tr in plan(items) for fmt in FORMATS]
    finite, repeat = True, 0.0
    t0 = time.time()
    with gzip.open(os.path.join(a.out, "trials.jsonl.gz"), "wt") as log:
        for k, (tr, fmt) in enumerate(trials):
            it = items[tr["item"]]
            score, mass, tokens = forward(tr, fmt)
            if k < 20:  # the same forward twice
                repeat = max(repeat, abs(forward(tr, fmt)[0] - score))
            finite = finite and bool(np.isfinite(score))
            log.write(json.dumps({"group": it["group"], "kind": it["kind"], "component": it["component"],
                                  "x": tr["x"], "j": tr["j"], "fmt": fmt, "n": tr["n"], "order": tr["order"],
                                  "arm": tr["arm"], "t_pos": tr["t_pos"], "o_pos": tr["o_pos"], "score": score,
                                  "mass": mass, "img_tokens": tokens,
                                  "truth": it[f"answer_{tr['x']}{tr['j']}"]}) + "\n")
            if k % 500 == 499 or k < 3:
                log.flush()
                print(f"trial {k + 1}/{len(trials)}  {time.time() - t0:.0f}s", flush=True)
    meta = {"model": a.model, "revision": a.revision, "dtype": a.dtype, "device": a.device, "split": a.split,
            "groups": len(items), "trials": len(trials), "limit": a.limit, "finite": finite, "repeat": repeat,
            "s_per_trial": (time.time() - t0) / len(trials), "env": hz.env_info(__file__),
            "sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
            "example_prompt_formats": {f: question_text(items[0], 0, f, 1) for f in FORMATS}}
    json.dump(meta, open(os.path.join(a.out, "g26_meta.json"), "w"), indent=1, default=hz.jsonable)
    print("finite", finite, "repeat", repeat, "s/trial", round(meta["s_per_trial"], 3))
    print("done", a.out, flush=True)  # rules are computed by scripts/e026_rules.py


if __name__ == "__main__":
    main()
