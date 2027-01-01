"""Control runs. CONTROL.md says what they are for and fixes the rules that read them (written before the first run).

This file is new and changes nothing in the other files. It imports them as they are.

Both inputs of a pair are treated alike when marks are removed. That can be done in three ways:
    reset      both inputs read the state after the chat prefix, as in all earlier runs
    foreign    both inputs read the state that one and the same unrelated input leaves, so each has a realistic past
    mean both  both inputs read the average state that 200 first inputs of other pairs leave: a past without one input's content
`kept` gives the question the state of the usual pass, `free` lets that state follow from the edited pass.
    mean      only the second input is edited: it reads the average state that 200 first inputs of other pairs leave
    shift     reset and kept, and the question sees the second input's keys and values moved by one vector per layer and head:
              the average change that the real past makes to them in 200 passes over other pairs
    random    the same with random vectors of the same length
    own       the same with each token's own change. Must give the usual answer, so it checks the code.
Averages for a pair always come from the other half of the pairs.

Text hybrids without positions (Olmo Hybrid, Granite) are computed block by block with saved caches, as in cached.py.

    python -m order_in_state.control --model Qwen/Qwen3.5-4B --data docci mention squad
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import real
from .cached import Text, _is_state, _stack, is_text_hybrid
from .combos import _named, _row, _todo
from .gdn import Edit, M, Plan
from .model import Runner

ORDER = ("usual", "exchanged", "reset kept", "reset free", "foreign kept", "foreign free", "mean both kept", "mean both free", "mean free", "shift", "random", "own")
CONTENT = ("usual", "reset kept", "reset free", "foreign kept", "foreign free", "mean both kept", "mean both free", "mean free")
TEXT = tuple(c for c in ORDER if c not in ("reset free", "foreign free", "mean both free"))        # text hybrids: the edited pass has no state of its own to go on from


# ---- the stored entries of the second input, as the question sees them ------------------------------------------------
class Entries:
    """Reads the keys (before rotation) and values of one span, or lets the tokens after it see them moved."""

    def __init__(self, model):
        self.take, self.add, self.on, self.span = None, None, False, None
        self.layers = []
        for m in model.modules():
            if isinstance(m, M.Qwen3_5Attention):
                l = m.layer_idx
                self.layers.append(l)
                m.k_norm.register_forward_hook(self._hook(l, "k", m.head_dim))
                m.v_proj.register_forward_hook(self._hook(l, "v", m.head_dim))
                m.forward = self._twice(m, m.forward)

    def _hook(self, l, part, dim):
        def f(_, __, out):
            if self.span is None:
                return None
            s, e = self.span
            x = out.reshape(*out.shape[:2], -1, dim)                         # batch, tokens, heads, dim
            if self.take is not None:
                self.take[l, part] = x[:, s:e].float().clone()
            if self.add is None or not self.on:
                return None
            x = x.clone()
            x[:, s:e] += self.add[l, part].to(x)
            return x.reshape(out.shape)
        return f

    def _twice(self, m, plain):
        def f(*a, **kw):
            out = plain(*a, **kw)
            if self.add is None:
                return out
            self.on = True
            try:
                moved = plain(*a, **kw)
            finally:
                self.on = False
            e = self.span[1]                                                 # only tokens after the span see the moved entries
            return (torch.cat([out[0][:, :e], moved[0][:, e:]], 1), *out[1:])
        return f

    def run(self, span, fn, take=None, add=None):
        self.span, self.take, self.add = span, take, add
        try:
            return fn()
        finally:
            self.span = self.take = self.add = None


def half(it):
    return int(it.cluster.removeprefix(it.meta["data"])) % 2


@torch.inference_mode()
def averages(run, ent, items):
    """Per half of the pairs: the mean state after the first input, and the mean change of the second input's entries."""
    tot, n = [collections.defaultdict(float), collections.defaultdict(float)], [0, 0]
    for recs in run.batches([i for i in items if i.meta["word"] == "first" and i.meta["about"] == 0]):
        batch, b = run.collate(recs)
        prep, st, new, old = run.prepare(batch), {}, {}, {}
        ent.run((b[2], b[3]), lambda: run.forward(prep, Plan(b, capture_states=st, keep=("end1",))), take=new)
        ent.run((b[2], b[3]), lambda: run.forward(prep, Plan(b, {2: Edit(read=False)})), take=old)
        for h in (0, 1):
            rows = [i for i, r in enumerate(recs) if half(r["item"]) == h]
            if rows:
                n[h] += len(rows)
                for k, v in st.items():
                    tot[h][k] = tot[h][k] + v[rows].double().sum(0)
                for k in new:
                    tot[h][k] = tot[h][k] + (new[k] - old[k])[rows].mean(1).double().sum(0)
    return [{k: (v / n[h]).float() for k, v in tot[h].items()} for h in (0, 1)]


@torch.inference_mode()
def run_control(run, ent, pool, n, d: Path, seed=0):
    items = pool.pairs(n, seed, ("first", "last"), content=True)
    order, content = [i for i in items if i.meta["family"] != "content"], [i for i in items if i.meta["family"] == "content"]
    by, t0 = {i.id: i for i in items}, time.time()
    avg = averages(run, ent, order)
    print(f"  averages: {time.time() - t0:.0f}s", flush=True)
    keys = [(l, p) for l in ent.layers for p in "kv"]
    g = torch.Generator().manual_seed(0)
    noise = {k: torch.randn(avg[0][k].shape, generator=g).to(avg[0][k]) for k in keys}
    fb, bb = run.collate([run.encode(pool.fixed_item(2))])
    foreign = {}
    run.forward(run.prepare(fb), Plan(bb, capture_states=foreign, keep=("end1",)))
    foreign = _named("foreign", foreign)
    for name, todo_items, conds in (("order", order, ORDER), ("content", content, CONTENT)):
        path, seen = d / f"control_{name}.jsonl", 0
        todo = _todo(path, todo_items, len(conds))
        with path.open("a") as f:
            for recs in run.batches(todo):
                batch, b = run.collate(recs)
                prep, span, own, real_kv, off_kv = run.prepare(batch), (b[2], b[3]), {}, {}, {}
                src = [avg[1 - half(r["item"])] for r in recs]                                   # the other half
                keep = ("start1", "end1", "end2")
                usual = run.margins(recs, ent.run(span, lambda: run.forward(prep, Plan(b, capture_states=own, keep=keep)), take=real_kv))
                donor = {**{k: v for k, v in own.items() if k[-1] == "start1"}, **_named("own", own), **foreign}
                donor |= {(*k[:-1], "mean:end1"): torch.stack([s[k] for s in src]).to(v) for k, v in own.items() if k[-1] == "end1"}
                if name == "order":
                    twin = {}
                    twins, tb = run.collate([run.encode(by[r["item"].twin]) for r in recs])
                    assert tb[:-1] == b[:-1]
                    run.forward(run.prepare(twins), Plan(tb, capture_states=twin, keep=("end1",)))
                    donor |= _named("twin", twin)
                q = "own:end2"
                edits = {
                    "exchanged": {1: Edit(donor_read="twin:end1"), 2: Edit(donor_read="start1", donor_end=q)},
                    "reset kept": {2: Edit(donor_read="start1", donor_end=q)}, "reset free": {2: Edit(donor_read="start1")},
                    "foreign kept": {1: Edit(donor_read="foreign:end1"), 2: Edit(donor_read="foreign:end1", donor_end=q)},
                    "foreign free": {1: Edit(donor_read="foreign:end1"), 2: Edit(donor_read="foreign:end1")},
                    "mean both kept": {1: Edit(donor_read="mean:end1"), 2: Edit(donor_read="mean:end1", donor_end=q)},
                    "mean both free": {1: Edit(donor_read="mean:end1"), 2: Edit(donor_read="mean:end1")},
                    "mean free": {2: Edit(donor_read="mean:end1")},
                }
                out = {"usual": usual}
                for c in conds:
                    if c in edits:
                        go = lambda: run.forward(prep, Plan(b, edits[c], donor=donor))
                        out[c] = run.margins(recs, ent.run(span, go, take=off_kv) if c == "reset kept" else go())
                if name == "order":
                    mean = {k: torch.stack([s[k] for s in src])[:, None] for k in keys}          # batch, 1, heads, dim
                    rand = {k: noise[k] * (mean[k].norm(dim=-1, keepdim=True) / noise[k].norm(dim=-1, keepdim=True)) for k in keys}
                    for c, add in (("shift", mean), ("random", rand), ("own", {k: real_kv[k] - off_kv[k] for k in keys})):
                        out[c] = run.margins(recs, ent.run(span, lambda: run.forward(prep, Plan(b, edits["reset kept"], donor=donor)), add=add))
                for i, r in enumerate(recs):
                    for c in conds:
                        f.write(_row(r["item"], c, out[c][i]))
                f.flush()
                seen += len(recs)
                print(f"  {name}: {seen}/{len(todo)} questions, {time.time() - t0:.0f}s", flush=True)


# ---- text hybrids: blocks with saved caches -----------------------------------------------------------------------------
@torch.inference_mode()
def run_control_text(run, pool, n, d: Path, seed=0):
    items, t0 = pool.pairs(n, seed, ("first", "last"), content=True), time.time()
    by = collections.defaultdict(list)
    for it in items:
        by[it.cluster, it.meta["flip"]].append(it)
    kv = [l for l in range(run.model.config.num_hidden_layers) if not _is_state(run, l)]
    pre = run.blocks(items[0])[0]
    _, p = run.step(pre)
    _, far = run.step(run.ids(pool.fixed[0]["text"])[: real.CUT] + run.ids("\n\n"), [p], p)
    # averages over the other half of the pairs
    tot, cnt = [collections.defaultdict(float), collections.defaultdict(float)], [0, 0]
    for (c, flip), its in by.items():
        h, (x, y) = half(its[0]), run.blocks(its[0])[1]
        _, x0 = run.step(x, [p], p)
        new, old = run.step(y, [p, x0], x0)[1], run.step(y, [p, x0], p)[1]
        cnt[h] += 1
        for l in range(len(x0)):
            for j in (0, 1):
                v = (new[l][j] - old[l][j]).mean(-2, keepdim=True) if l in kv else x0[l][j]      # entries: one vector per head, states: as they are
                tot[h][l, j] = tot[h][l, j] + v.double()
    avg = [{k: (v / cnt[h]).float() for k, v in tot[h].items()} for h in (0, 1)]
    g = torch.Generator().manual_seed(0)
    noise = {(l, j): torch.randn(avg[0][l, j].shape, generator=g).to(avg[0][l, j].device) for l in kv for j in (0, 1)}
    print(f"  averages: {time.time() - t0:.0f}s", flush=True)
    paths = {"order": d / "control_order.jsonl", "content": d / "control_content.jsonl"}
    kind = lambda i: "content" if i.meta["family"] == "content" else "order"
    todo = {i.id for k, f in paths.items() for i in _todo(f, [i for i in items if kind(i) == k], len(TEXT))}
    files = {k: f.open("a") for k, f in paths.items()}
    for i, ((c, flip), its) in enumerate(by.items()):
        its = [it for it in its if it.id in todo]
        if its:
            a = avg[1 - half(its[0])]
            mean = [tuple(a[l, j].to(p[l][j]) for j in (0, 1)) if l not in kv else None for l in range(len(p))]
            _, (x, y), _, _ = run.blocks(its[0])
            go = lambda ids, before, state: run.step(ids, before, state)[1]
            x0, y0 = go(x, [p], p), go(y, [p], p)
            y1, yr, xs = go(y, [p, x0], x0), go(y, [p, x0], p), go(x, [p], y0)
            xf, xm = go(x, [p], far), go(x, [p], mean)
            move = lambda f: [tuple(yr[l][j] + f(l, j).to(yr[l][j]) for j in (0, 1)) if l in kv else yr[l] for l in range(len(yr))]
            size = lambda l, j: noise[l, j] * (a[l, j].norm(dim=-1, keepdim=True) / noise[l, j].norm(dim=-1, keepdim=True))
            ym = go(y, [p, x0], mean)
            cells = {"usual": (x0, y1, y1), "exchanged": (xs, go(y, [p, xs], p), y1), "reset kept": (x0, yr, y1), "foreign kept": (xf, go(y, [p, xf], far), y1),
                     "mean both kept": (xm, go(y, [p, xm], mean), y1), "mean free": (x0, ym, ym), "shift": (x0, move(lambda l, j: a[l, j]), y1),
                     "random": (x0, move(size), y1), "own": (x0, move(lambda l, j: y1[l][j] - yr[l][j]), y1)}
            store = _stack([[tuple(torch.cat([p[l][j], u[l][j], w[l][j]], -2) for j in (0, 1)) if l in kv else p[l] for l in range(len(p))] for u, w, _ in (cells[k] for k in TEXT)])
            end = _stack([cells[k][2] for k in TEXT])
            for it in its:
                _, _, qn, cand = run.blocks(it)
                lg, _ = run.step([qn] * len(TEXT), [store], end)
                f = files[kind(it)]
                for k, v in zip(TEXT, (lg[:, cand[0]] - lg[:, cand[1]]).tolist()):
                    f.write(_row(it, k, v))
            [f.flush() for f in files.values()]
        if i % 20 == 19 or i + 1 == len(by):
            print(f"  control: {i + 1}/{len(by)} prompts, {time.time() - t0:.0f}s", flush=True)
    [f.close() for f in files.values()]


# ---- reading the results ------------------------------------------------------------------------------------------------
def boot(f, *a, n=2000):
    r = np.random.default_rng(0)
    m = len(a[0])
    v = [f(*(x[i] for x in a)) for i in (r.integers(0, m, m) for _ in range(n))]
    return f(*a), *np.quantile(v, [0.025, 0.975])


def load(path):
    T = collections.defaultdict(lambda: collections.defaultdict(dict))
    for ln in path.read_text().splitlines():
        r = json.loads(ln)
        T[r["cluster"]][r["combo"]][r["word"], r["flip"], str(r["about"])] = r["margin"]
    return T


def read(d: Path, tag):
    """Numbers and verdicts of one model and dataset. Also writes control.json with the values of every pair."""
    T, A = load(d / "control_order.jsonl"), load(d / "control_content.jsonl")
    have = {k for c in T.values() for k in c}
    order, content = [k for k in ORDER if k in have], [k for k in CONTENT if k in have]
    cl = [c for c in T if all(len(T[c].get(k, ())) == 8 for k in order)]
    H = {k: np.array([[sum(T[c][k][w, x, a] for x in (0, 1) for a in "01") / 2 for w in ("first", "last")] for c in cl]) for k in order}
    u, pm = H["usual"].mean(1), lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
    rel = lambda f: {k: boot(lambda a, b: a.mean() / b.mean(), f(H[k]), u) for k in order}
    S, D = rel(lambda h: h.mean(1)), rel(lambda h: (h[:, 1] - h[:, 0]) / 2)
    R = {k: [100 * float((H[k][:, j] > 0).mean()) for j in (0, 1)] + [100 * float((H[k] > 0).all(1).mean())] for k in order}
    worst = max(abs(T[c]["own"][q] - T[c]["usual"][q]) for c in cl for q in T[c]["own"])
    follows = R["usual"][2] >= 60 and S["usual"][0] > 0 and boot(np.mean, u)[1] > 0
    lines = [f"{tag} | pairs {len(cl)} | {'FOLLOWS' if follows else 'DOES NOT FOLLOW'} both words ({R['usual'][2]:.0f}%) | own entries give the usual answer within {worst:.4f} | usual signal {u.mean():.2f} logits"]
    for k in order:
        lines.append(f"  {k:14s} signal {pm(S[k])}  lean {pm(D[k])}  first {R[k][0]:3.0f}%  last {R[k][1]:3.0f}%  both {R[k][2]:3.0f}%")
    cc = [c for c in A if all(k in A[c] for k in content)]
    C = {k: np.array([np.mean([m > 0 for m in A[c][k].values()]) for c in cc]) for k in content}
    loss = {k: boot(lambda a, b: a.mean() - b.mean(), C[k], C["usual"]) for k in content}
    for k in content:
        lines.append(f"  content, {k:14s} right {100 * C[k].mean():3.0f}%  against usual " + "%+.0f [%+.0f,%+.0f] points" % tuple(100 * x for x in loss[k]))
    kept = lambda k: "KEPT" if loss[k][0] >= -0.05 and loss[k][1] > -0.10 else "NOT KEPT"
    def back(k):
        return "restores" if S[k][0] >= .75 and S[k][1] > .65 and R[k][2] >= R["usual"][2] - 10 else "does not restore" if S[k][0] <= .25 and S[k][2] < .35 else "partial"
    side = lambda g: "BELOW" if g[2] < 0 else "ABOVE" if g[1] > 0 else "AT"
    for k in ("reset", "foreign", "mean both"):
        g, e = (boot(lambda a, x, b, z: (a.mean() - (x.mean() + b.mean()) / 2) / z.mean(), f(H[k + " kept"]), f(H["exchanged"]), f(H["usual"]), u) for f in (lambda h: h.mean(1), lambda h: (h[:, 1] - h[:, 0]) / 2))
        lines.append(f"  VERDICT {k}: signal {side(g)} the midpoint {pm(g)}, lean {side(e)} it {pm(e)}, content {kept(k + ' kept')}" + (f" (recomputed state: {kept(k + ' free')})" if k + " free" in content else ""))
    lines.append(f"  VERDICT mean past {back('mean free')}, shared shift {back('shift')}, random shift {back('random')}")
    (d / "control.json").write_text(json.dumps(dict(conds=order, H=[[[round(float(H[k][i, j]), 4) for k in order] for j in (0, 1)] for i in range(len(cl))],
                                                    content_conds=content, content=[[round(float(C[k][i]), 3) for k in content] for i in range(len(cc))], own=worst), separators=(",", ":")))
    return lines


def main():
    p = argparse.ArgumentParser(description="control runs, see CONTROL.md")
    p.add_argument("--model", required=True)
    p.add_argument("--data", nargs="*", default=["docci", "mention", "squad"], choices=["docci", "mention", "squad"])
    p.add_argument("--pairs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--out", default="results_control")
    a = p.parse_args()
    text, everything = is_text_hybrid(a.model), []
    run = Text(a.model, getattr(torch, a.dtype)) if text else Runner(a.model, a.batch_size, getattr(torch, a.dtype))
    ent = None if text else Entries(run.model)
    for name in [d for d in a.data if not (text and d == "docci")]:
        d = Path(a.out) / a.model.rstrip("/").split("/")[-1] / "control" / name
        d.mkdir(parents=True, exist_ok=True)
        print(f"[{a.model}] {name}", flush=True)
        pool = real.Pool(name, 0, run.tok)
        run_control_text(run, pool, a.pairs, d) if text else run_control(run, ent, pool, a.pairs, d)
        lines = read(d, f"{a.model.rstrip('/').split('/')[-1]} {name} {a.dtype}")
        (d / "control.txt").write_text("\n".join(lines) + "\n")
        everything += lines
        if not text:
            run._pix.clear()
    print("\n".join(everything))


if __name__ == "__main__":
    main()
