"""Where is the mark? The second input is read with or without the state left by the first. Reading it leaves two things for the
question: keys and values in the attention cache, and what it wrote into the recurrent state. Each is taken from the run with
the mark (1) or without it (0):
    KS = 11  usual prompt          10  mark only in the stored entries
         00  marks removed         01  mark only in the state the question starts from
The first input, attention between the inputs, positions and the question's tokens are the same in all four.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch

from .combos import _named, _row, _todo
from .gdn import Edit, Plan


@torch.inference_mode()
def run_locate(run, items, path: Path):
    todo, t0, seen = _todo(path, items, 4), time.time(), 0
    with path.open("a") as f:
        for recs in run.batches(todo):
            batch, b = run.collate(recs)
            prep = run.prepare(batch)
            with_, without, keep = {}, {}, ("end2",)
            here = run.margins(recs, run.forward(prep, Plan(b, capture_states=with_, keep=keep)))
            off = run.margins(recs, run.forward(prep, Plan(b, {2: Edit(donor_read="start1")}, capture_states=without, keep=keep)))
            donor = {**_named("with", with_), **_named("without", without)}
            kv = run.margins(recs, run.forward(prep, Plan(b, {2: Edit(donor_end="without:end2")}, donor=donor)))
            st = run.margins(recs, run.forward(prep, Plan(b, {2: Edit(donor_read="start1", donor_end="with:end2")}, donor=donor)))
            same = run.margins(recs, run.forward(prep, Plan(b, {2: Edit(donor_end="with:end2")}, donor=donor)))      # check: must equal the usual prompt
            for name, ms in (("11", here), ("10", kv), ("01", st), ("00", off)):
                for r, m, s in zip(recs, ms, same):
                    f.write(_row(r["item"], name, m, **({"one_pass": float(s)} if name == "11" else {})))
            f.flush(); seen += len(recs)
            print(f"  locate: {seen}/{len(todo)} questions, {time.time() - t0:.0f}s", flush=True)
