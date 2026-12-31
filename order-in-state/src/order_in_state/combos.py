"""All combinations of the four routes.

With two inputs, order can reach the answer in four ways. Each can be set to its value in the prompt as given (0) or to its
value in the prompt with the two inputs in the other order (1):
    S  states      the recurrent state (and convolution context) each input starts to read from
    A  attention   which of the two inputs can attend to the other
    P  positions   the rotary positions of the two inputs (models that have them)
    Q  question    the recurrent state from which the question goes on
Setting all of them to 1 gives the other prompt, so the answer must turn over completely. That is checked for every item.
The 16 combinations then split the reversal between the routes with nothing left over.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import torch

from .gdn import Edit, Plan

ROUTES = "SAPQ"


def _named(tag, states):
    return {(*k[:-1], f"{tag}:{k[-1]}"): v for k, v in states.items()}


def _todo(path: Path, items, n_combos):
    """Reads a results file, drops half-written items and returns what is still missing."""
    if not path.exists():
        return items
    by = {}
    for ln in path.read_text().splitlines():
        try:
            r = json.loads(ln); by.setdefault(r["id"], []).append(ln)
        except json.JSONDecodeError:
            pass
    whole = {i: ls for i, ls in by.items() if len(ls) == n_combos}
    path.write_text("".join(x + "\n" for ls in whole.values() for x in ls))
    return [i for i in items if i.id not in whole]


def _row(it, combo, m, **kw):
    return json.dumps(dict(id=it.id, cluster=it.cluster, word=it.meta["word"], flip=it.meta["flip"], about=it.meta["about"], combo=combo, margin=float(m), **kw), ensure_ascii=False) + "\n"


@torch.inference_mode()
def run_combos(run, items, path: Path):
    """Qwen3.5 and Qwen3-VL, images or passages. One pass per combination."""
    by = {i.id: i for i in items}
    names = ROUTES if run.recurrent else "AP"
    combos = [dict(zip(names, x)) for x in itertools.product((0, 1), repeat=len(names))]
    label = lambda c: "".join(str(c.get(r, "-")) for r in ROUTES)
    todo, t0, seen = _todo(path, items, len(combos)), time.time(), 0
    with path.open("a") as f:
        for recs in run.batches(todo):
            batch, b = run.collate(recs)
            prep = run.prepare(batch)
            blocks = [(b[1], b[2]), (b[2], b[3])]
            other = [run.encode(by[r["item"].twin]) for r in recs]
            twins, tb = run.collate(other)
            assert tb[:-1] == b[:-1]
            own, twin, keep = {}, {}, ("start1", "end1", "end2")
            here = run.margins(recs, run.forward(prep, Plan(b, capture_states=own, keep=keep) if run.recurrent else None))
            there = run.margins(other, run.forward(run.prepare(twins), Plan(tb, capture_states=twin, keep=keep) if run.recurrent else None))
            donor = {**{k: v for k, v in own.items() if k[-1] == "start1"}, **_named("own", own), **_named("twin", twin)}
            for c in combos:
                if not any(c.values()):
                    ms = here
                else:
                    plan = None
                    if run.recurrent:
                        plan = Plan(b, {1: Edit(donor_read="twin:end1" if c["S"] else "start1"),
                                        2: Edit(donor_read="start1" if c["S"] else "own:end1", donor_end="twin:end2" if c["Q"] else "own:end2")}, donor=donor)
                    ms = run.margins(recs, run.forward(prep, plan, swap=blocks if c["P"] else None, flip=blocks if c["A"] else None))
                for r, m, z in zip(recs, ms, there):
                    f.write(_row(r["item"], label(c), m, **({"other_prompt": float(z)} if all(c.values()) else {})))     # margins are logit(right) - logit(wrong) in the prompt as given
            f.flush(); seen += len(recs)
            print(f"  combos: {seen}/{len(todo)} questions, {time.time() - t0:.0f}s", flush=True)
