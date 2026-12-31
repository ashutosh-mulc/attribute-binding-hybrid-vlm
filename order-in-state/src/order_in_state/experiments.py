"""The experiments. DESIGN.md says what each one is for and what would sink it."""
from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path

import torch

from . import data, real
from .gdn import Edit, Plan
from .model import Runner
from .combos import run_combos
from .locate import run_locate
from .theory import leakage_identity, order_decomposition

CELLS = {f"R{r}E{e}F{f}": Edit(read=bool(r), erase=bool(e), fade=bool(f)) for r, e, f in itertools.product((1, 0), repeat=3)}
OFF, GAINS = Edit(False, False, False), (0.25, 0.5, 1.0, 2.0, 4.0)
REAL = ("docci", "squad", "mention", "clevr", "gqa")
PRESETS = {  # number of groups of inputs per experiment
    "smoke": dict(combos=2, locate=2, measure=2, routes=2, gain=2, rank=1, layers=1, apart=2, clause=2, language=1, repair=2),
    "pilot": dict(combos=24, locate=24, measure=16, routes=24, gain=24, rank=8, layers=12, apart=12, clause=24, language=12, repair=16),
    "full": dict(combos=200, locate=200, measure=64, routes=200, gain=200, rank=60, layers=60, apart=100, clause=132, language=100, repair=200),
}
ONLY_DRAWN, ONLY_REAL = {"clause", "language", "repair"}, {"apart", "combos", "locate"}


BRIEF = ("R1E1F1", "R0E1F1", "unrelated input", "attention cut", "together", "apart", "apart + one mark", "apart + counted marks")   # what `combos` does not cover


def route_cells(targets):
    return {name: dict(edits={t: ed for t in targets}) for name, ed in CELLS.items()}


def conditions(exp: str, run: Runner):
    if not run.recurrent:      # attention-only control model
        return {"routes": {"R1E1F1": {}, "position swap": dict(swap=True)}, "apart": {"together": {}, "apart": dict(cut="all")}}.get(exp, {})
    if exp == "apart":         # inputs 2, 3, ... are encoded without seeing the earlier ones, then joined
        each = lambda f: {t: f(t) for t in range(2, real.FIXED + 1)}
        return {
            "together": {},
            "apart": dict(cut="all", edits=each(lambda t: Edit(read=False))),
            "apart + one mark": dict(cut="all", edits=each(lambda t: Edit(donor_read="end1")), donor="fixed"),
            "apart + counted marks": dict(cut="all", edits=each(lambda t: Edit(donor_read=f"end{t - 1}")), donor="fixed"),
            "apart, last state only": dict(cut="all", edits=each(lambda t: Edit(restart="start1"))),
            "apart, last state only + one mark": dict(cut="all", edits=each(lambda t: Edit(restart="end1")), donor="fixed"),
        }
    if exp == "routes":
        c = route_cells([2])
        c["unrelated input"] = dict(edits={2: Edit(donor_read="end1", donor_end=None)}, donor="other")   # a past, but the wrong one
        c["position swap"] = dict(swap=True)
        c["attention cut"] = dict(cut=True)
        c["attention cut + routes off"] = dict(cut=True, edits={2: OFF})
        c["transplant marks"] = dict(edits={1: Edit(donor_read="end1"), 2: Edit(donor_read="start1")}, donor=True)
        c["transplant carried state"] = dict(edits={2: Edit(donor_end="end2")}, donor=True)
        c["transplant both"] = dict(edits={1: Edit(donor_read="end1"), 2: Edit(donor_read="start1", donor_end="end2")}, donor=True)
        return c
    if exp == "gain":
        return {f"{mode} x{g}": dict(edits={2: Edit(read=mode == "natural", erase=mode == "natural", fade=True, gain=g)}) for mode in ("natural", "fade only") for g in GAINS}
    if exp in ("clause", "language"):
        return route_cells([2])
    if exp == "rank":
        return route_cells([2, 3])
    if exp == "repair":        # protect older images from being overwritten (E) or faded (F); keep the marks
        return {f"E{e}F{f}": dict(edits={t: Edit(erase=e, fade=f) for t in range(2, 17)}) for e in (1.0, 0.5, 0.0) for f in (1.0, 0.5, 0.0)}
    if exp == "layers":
        return {"R1E1F1": dict(edits={}), **{f"layer {l}": dict(edits={2: OFF}, layers={l}) for l in run.recurrent}}
    raise KeyError(exp)


def items_for(exp, n, seed, folder=None, words=None, pool=None):
    if pool is not None:
        if exp == "routes":
            return pool.pairs(n, seed, words)
        if exp in ("gain", "layers", "measure"):
            return pool.pairs(n, seed, ("first", "last"), content=False)
        return dict(rank=pool.ranks, apart=pool.lists)[exp](n, seed)
    if exp == "measure":
        return data.image_items(n, seed, words=("first",), content=False, folder=folder)
    if exp == "routes":
        return data.image_items(n, seed, words=words, folder=folder)
    if exp in ("gain", "layers"):
        return data.image_items(n, seed, words=("first", "last"), content=False, folder=folder)
    if exp == "language":
        return data.image_items(n, seed, langs=("en", "hi", "zh", "es", "de"), words=("first", "last"), content=False)
    if exp == "clause":
        return data.clause_items(n, seed)
    if exp == "repair":
        return data.list_items(n, seed)
    if exp == "rank":
        return data.rank_items(n, seed)
    raise KeyError(exp)


def run_behaviour(run: Runner, exp: str, n: int, out: Path, seed=0, folder=None, words=None, pool=None, brief=False):
    conds = conditions(exp, run)
    if brief:
        conds = {c: s for c, s in conds.items() if c in BRIEF}
    if not conds:
        return
    path = out / f"{exp}.jsonl"
    done = set()
    if path.exists():
        lines = path.read_text().splitlines()
        good = []
        for ln in lines:                                           # a killed job can leave half a line
            try:
                r = json.loads(ln); done.add((r["id"], r["cond"])); good.append(ln)
            except json.JSONDecodeError:
                pass
        path.write_text("".join(g + "\n" for g in good))
    items = items_for(exp, n, seed, folder, words, pool)
    by_id = {it.id: it for it in items}
    if exp == "routes" and run.recurrent:                              # for each pair, a pair with none of its colours or shapes if possible
        one = {}
        for it in items:
            one.setdefault((it.cluster, it.meta["flip"]), it)
        names = list(dict.fromkeys(c for c, _ in one))
        parts = {c: set("|".join(c.split("|")[:2]).replace("|", "-").split("-")) for c in names}
        if pool is not None:                                             # real inputs: simply the next pair
            other = {(c, f): one[names[(i + 1) % len(names)], f] for i, c in enumerate(names) for f in (0, 1)}
        else:
            names.sort()
            other = {(c, f): one[min((n for n in names if n != c), key=lambda n: (len(parts[n] & parts[c]), n)), f] for c in names for f in (0, 1)}
    t0, seen, fixed = time.time(), 0, {}
    with path.open("a") as f:
        for recs in run.batches(items):
            seen += len(recs)
            todo = {c: s for c, s in conds.items() if any((r["item"].id, c) not in done for r in recs)}
            if not todo:
                continue
            batch, bounds = run.collate(recs)
            prep, donor, stranger = run.prepare(batch), {}, {}
            k, lab = len(bounds) - 3, bool(recs[0]["item"].meta.get("labelled"))     # number of inputs in the prompt
            if any(s.get("donor") == "fixed" for s in todo.values()) and (k, lab) not in fixed:
                one_batch, fb = run.collate([run.encode(pool.fixed_item(k, lab))])
                fixed[k, lab] = {}
                run.forward(run.prepare(one_batch), Plan(fb, capture_states=fixed[k, lab], keep=tuple(f"end{i}" for i in range(1, k))))
            if any(s.get("donor") in (True, "other") for s in todo.values()):
                twins, tb = run.collate([run.encode(by_id[r["item"].twin]) for r in recs])
                assert tb[:-1] == bounds[:-1]
                run.forward(run.prepare(twins), Plan(tb, capture_states=donor, keep=("start1", "end1", "end2")))
                strangers, sb = run.collate([run.encode(other[r["item"].cluster, r["item"].meta["flip"]]) for r in recs])
                assert sb[1:3] == bounds[1:3]
                run.forward(run.prepare(strangers), Plan(sb, capture_states=stranger, keep=("end1",)))
            block = [(bounds[i], bounds[i + 1]) for i in range(1, k + 1)]
            cuts = {None: None, True: [tuple(block[:2])], "all": list(itertools.combinations(block, 2))}
            for c, s in todo.items():
                last = len(bounds) - 2                                       # the question itself is never edited
                edits = {t: v for t, v in s.get("edits", {}).items() if t < last}
                plan = Plan(bounds, edits, s.get("layers"), {"other": stranger, True: donor, "fixed": fixed.get((k, lab))}.get(s.get("donor"))) if run.recurrent else None
                logits = run.forward(prep, plan, swap=block[:2] if s.get("swap") else None, cut=cuts[s.get("cut")])
                for r, m in zip(recs, run.margins(recs, logits)):
                    it = r["item"]
                    f.write(json.dumps(dict(id=it.id, cluster=it.cluster, cond=c, margin=m, **it.meta), ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {exp}: {seen}/{len(items)} items, {time.time() - t0:.0f}s", flush=True)


@torch.inference_mode()
def run_measure(run: Runner, n: int, out: Path, seed=0, folder=None, pool=None):
    """Split the real state's order signal into fade, erase and prompt parts, per layer and head."""
    path = out / "measure.json"
    if path.exists() or not run.recurrent:
        return
    items = [it for it in items_for("measure", n, seed, folder, pool=pool) if it.meta["word"] == "first" and it.meta["flip"] == 0 and it.meta.get("swap", it.meta.get("about")) == 0]
    acc, w, worst = {}, 0, 0.0
    for recs in run.batches(items):
        batch, bounds = run.collate(recs)
        ops, states = {}, {}
        run.forward(run.prepare(batch), Plan(bounds, capture_ops=ops, capture_states=states, keep=("start1",)))
        for l in run.recurrent:
            A, B = ops[l, 1], ops[l, 2]
            d = order_decomposition(states[l, "start1"], A, B)
            for k, v in d.items():
                acc.setdefault((l, k), []).append(v.cpu())
        A, B = ops[run.recurrent[0], 1], ops[run.recurrent[0], 2]
        from .gdn import rule
        lhs, rhs = leakage_identity(rule(*A)[1], B)
        worst = max(worst, ((lhs - rhs).abs() / lhs.abs().clamp_min(1e-12)).max().item())
        w += len(recs)
    table = {}
    for (l, k), v in acc.items():
        table.setdefault(str(l), {})[k] = torch.cat(v).mean(0).tolist()      # mean over pairs, one value per head
    path.write_text(json.dumps(dict(n_pairs=w, identity_error=worst, layers=table)))
    print(f"  measure: {w} pairs, overwrite = leakage up to {worst:.1e}")


def run_all(model, preset, out, seed=0, folder=None, only=None, batch_size=16, pairs=None, words=None, datasets=("docci", "squad"), dtype=None, brief=False):
    sizes = {k: pairs or v for k, v in PRESETS[preset].items()}
    import torch
    from .cached import Text, is_text_hybrid, run_combos_text, run_locate_text
    kind = dict(float32=torch.float32, bfloat16=torch.bfloat16, float16=torch.float16).get(dtype)
    text = is_text_hybrid(model)
    if text:
        only, datasets = [e for e in ("combos", "locate") if not only or e in only], [d for d in datasets if d in ("squad", "mention")]
    run = Text(model, kind or torch.float32) if text else Runner(model, batch_size, kind)
    for name in datasets:
        d = Path(out) / model.rstrip("/").split("/")[-1] / preset / name
        d.mkdir(parents=True, exist_ok=True)
        pool = real.Pool(name, seed, run.tok) if name in REAL else None
        (d / "config.json").write_text(json.dumps(dict(model=model, preset=preset, data=name, seed=seed, folder=folder, sizes=sizes, recurrent=run.recurrent, dtype=str(run.model.dtype), px=os.environ.get("OIS_PX", ""))))
        for exp, n in sizes.items():
            if (only and exp not in only) or exp in (ONLY_DRAWN if pool else ONLY_REAL):
                continue
            print(f"[{model}] {name}: {exp}", flush=True)
            if exp == "combos":
                items = pool.pairs(n, seed, ("first", "last"), content=False)
                (run_combos_text if text else run_combos)(run, items, d / "combos.jsonl")
                continue
            if exp == "locate":
                if run.recurrent:
                    (run_locate_text if text else run_locate)(run, pool.pairs(n, seed, ("first", "last"), content=False), d / "locate.jsonl")
                continue
            run_measure(run, n, d, seed, folder, pool) if exp == "measure" else run_behaviour(run, exp, n, d, seed, folder, words, pool, brief)
        if not text:
            run._pix.clear()
    return Path(out)
