"""Three further tests, see EXTRA.md: removal (attention against marks), length (longer paragraphs), open (no yes and no).

    python -m order_in_state.extra --model Qwen/Qwen3.5-4B --tests removal length open
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from . import real
from .combos import _named, _row, _todo
from .data import Item
from .gdn import Edit, Plan, use_plan
from .model import Runner

LENGTHS, TAIL = (96, 384, 1536), 96
KEEP = ("start1", "end1", "end2")
CONDS = dict(removal=("usual", "exch A", "cut A", "exch S", "reset kept", "reset free"),
             length=("usual", "exch S", "exch A", "exch P", "exch Q", "reset kept", "reset free", "foreign", "cut A"),
             open=("usual", "exch S", "reset kept", "reset free", "foreign", "cut A"))
PLAIN = dict(removal=("usual", "exch A", "exch P", "cut A"), length=("usual", "exch A", "exch P", "cut A"), open=("usual", "exch A", "exch P", "cut A"))    # attention-only models
STOP = set("a an the of in on at to with and or is are was were it its this that there by for from as be has have one two view shot image photo picture close up outdoor indoor outdoors indoors side front eye level angle medium angled facing".split())


class Run(Runner):
    """The runner of the other experiments, for inputs given as tokens and for answers of many tokens."""

    def encode(self, it):
        if "ids" not in it.meta:
            r = super().encode(it)
        else:
            text = self.proc.apply_chat_template([dict(role="user", content=[dict(type="text", text="@@BODY@@")])], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            pre, post = text.split("@@BODY@@")
            f = lambda t: self.tok(t, add_special_tokens=False).input_ids
            ids, gap = f(pre), f("\n\n")
            bounds = [0, len(ids)]
            for body in it.meta["ids"]:
                ids = ids + list(body) + gap
                bounds.append(len(ids))
            a, b = (f(x) for x in it.answers)
            assert a[0] != b[0]
            ids = ids + f(it.question + post)
            r = dict(item=it, ids=torch.tensor(ids), cand=(a[0], b[0]), bounds=[*bounds, len(ids)])
        if "answer" in it.meta:
            tail = self.tok(it.meta["answer"], add_special_tokens=False).input_ids
            r["n"] = len(tail)
            r["ids"] = torch.cat([r["ids"], torch.tensor(tail, dtype=r["ids"].dtype)])
            r["bounds"] = [*r["bounds"][:-1], len(r["ids"])]
        return r

    @torch.inference_mode()
    def hidden(self, prep, plan=None, swap=None, cut=None, flip=None):
        """As Runner.forward, but for all tokens."""
        head, self.model.lm_head = self.model.lm_head, torch.nn.Identity()
        try:
            keep = {}
            h = self.model.model.register_forward_hook(lambda m, a, out: keep.update(x=out.last_hidden_state))
            super().forward(prep, plan, swap=swap, cut=cut, flip=flip)
            h.remove()
        finally:
            self.model.lm_head = head
        return keep["x"]

    def sentence_scores(self, recs, hidden):
        """Log-probability of the answer, summed over its tokens."""
        out = []
        for i, r in enumerate(recs):
            L = len(r["ids"])
            lp = self.model.lm_head(hidden[i, L - r["n"] - 1 : L - 1]).float().log_softmax(-1)
            out.append(lp.gather(-1, r["ids"][L - r["n"] :, None].to(lp.device)).sum().item())
        return out


def plans(b):
    """Edits of the two inputs (segments 1 and 2), as in combos.py and control.py."""
    q, blocks, usual = "own:end2", [(b[1], b[2]), (b[2], b[3])], {1: Edit(donor_read="start1"), 2: Edit(donor_read="own:end1", donor_end="own:end2")}
    return {
        "exch S": ({1: Edit(donor_read="twin:end1"), 2: Edit(donor_read="start1", donor_end=q)}, {}),
        "exch A": (usual, dict(flip=blocks)), "exch P": (usual, dict(swap=blocks)),
        "exch Q": ({2: Edit(donor_read="own:end1", donor_end="twin:end2")}, {}),
        "reset kept": ({2: Edit(donor_read="start1", donor_end=q)}, {}), "reset free": ({2: Edit(donor_read="start1")}, {}),
        "foreign": ({2: Edit(donor_read="foreign:end1")}, {}), "cut A": ({}, dict(cut=blocks)),
    }


@torch.inference_mode()
def sweep(run, items, conds, path: Path, foreign, score="margins"):
    by, seen, t0 = {i.id: i for i in items}, 0, time.time()
    todo = _todo(path, items, len(conds))
    go = (lambda recs, prep, plan, **kw: run.margins(recs, run.forward(prep, plan, **kw))) if score == "margins" else (lambda recs, prep, plan, **kw: run.sentence_scores(recs, run.hidden(prep, plan, **kw)))
    with path.open("a") as f:
        for recs in run.batches(todo):
            batch, b = run.collate(recs)
            prep, own, twin = run.prepare(batch), {}, {}
            out = {"usual": go(recs, prep, Plan(b, capture_states=own, keep=KEEP))}
            if run.recurrent and ("exch S" in conds or "exch Q" in conds):
                twins, tb = run.collate([run.encode(by[r["item"].twin]) for r in recs])
                assert tb[:-1] == b[:-1]
                run.forward(run.prepare(twins), Plan(tb, capture_states=twin, keep=KEEP))
            donor = {**{k: v for k, v in own.items() if k[-1] == "start1"}, **_named("own", own), **_named("twin", twin), **foreign}
            for c in conds[1:]:
                ed, kw = plans(b)[c]
                out[c] = go(recs, prep, Plan(b, ed, donor=donor) if ed and run.recurrent else None, **kw)
            for i, r in enumerate(recs):
                for c in conds:
                    f.write(_row(r["item"], c, out[c][i]))
            f.flush(); seen += len(recs)
            print(f"  {path.parent.name}: {seen}/{len(todo)} questions, {time.time() - t0:.0f}s", flush=True)


def state_of(run, item):
    b, out = None, {}
    batch, b = run.collate([run.encode(item)])
    run.forward(run.prepare(batch), Plan(b, capture_states=out, keep=("end1",)))
    return _named("foreign", out)


# ---- longer paragraphs --------------------------------------------------------------------------------------------------
def articles(folder: Path):
    """Paragraphs of every SQuAD training article in their order, with the marked answers."""
    f = folder / "articles.json"
    if not f.exists():
        import pyarrow.parquet as pq
        from .prepare import URL
        rows, art = pq.read_table(io.BytesIO(urllib.request.urlopen(URL["squad"]).read())).to_pylist(), {}
        for r in rows:
            ps = art.setdefault(r["title"], [])
            if not ps or ps[-1]["text"] != r["context"]:
                ps.append(dict(text=r["context"], answers=[]))
            ps[-1]["answers"] += [[t, s + len(t)] for t, s in zip(r["answers"]["text"], r["answers"]["answer_start"])]
        f.write_text(json.dumps(art, ensure_ascii=False))
    return json.loads(f.read_text())


def long_pairs(run, n, folder: Path, seed=0):
    """For each pair: the tokens of both inputs at full length, one phrase each. Also one held-out input."""
    ids_of, r, pool = (lambda t: run.tok(t, add_special_tokens=False).input_ids), random.Random(f"{seed}-length"), []
    good = lambda a: 4 <= len(a) and re.search("[A-Z0-9]", a) and len(a.split()) <= 6 and '"' not in a
    art = articles(folder)
    for title in sorted(art):
        ps, size = art[title], []
        for p in ps:
            size.append(len(ids_of(p["text"] + "\n")))
        ok = []
        for i, p in enumerate(ps):
            if sum(size[:i]) < LENGTHS[-1] + 8:
                continue
            enc = run.tok(p["text"], add_special_tokens=False, return_offsets_mapping=True)
            if len(enc["input_ids"]) < TAIL:
                continue
            last = enc["offset_mapping"][TAIL - 1][1]
            facts = list(dict.fromkeys(a for a, e in p["answers"] if e <= last and good(a)))
            if facts:
                ok.append((i, facts, enc["input_ids"][:TAIL], p["text"][:last]))
        if ok:
            i, facts, tail, end = r.choice(ok)
            before = "\n".join(p["text"] for p in ps[:i]) + "\n"
            head = ids_of(before)[-(LENGTHS[-1] - TAIL) :]
            pool.append(dict(title=title, facts=facts, ids=head + tail, head=run.tok.decode(head).lower(), all=(run.tok.decode(head) + end).lower()))
    r.shuffle(pool)
    spare, rest, out = pool[0], pool[1:], []
    while len(out) < n and len(rest) >= 2:
        x = rest.pop()
        for j in range(len(rest) - 1, -1, -1):
            y = rest[j]
            fx = [f for f in x["facts"] if f.lower() not in y["all"] and f.lower() not in x["head"]]
            fy = [f for f in y["facts"] if f.lower() not in x["all"] and f.lower() not in y["head"]]
            if fx and fy:
                rest.pop(j); out.append(((x, r.choice(fx)), (y, r.choice(fy)))); break
    print(f"  length: {len(pool)} articles, {len(out)} pairs", flush=True)
    return out, spare


def long_items(pairs, T):
    out = []
    for i, g in enumerate(pairs):
        for flip in (0, 1):
            order = g[::-1] if flip else g
            for w, pos in (("first", 0), ("last", 1)):
                for about in (0, 1):
                    yes = order[pos][0] is g[about][0]
                    out.append(Item(segments=(), id=f"long{i}/{w}/{flip}{about}", cluster=f"long{i}", question=real.ask("passage", w, g[about][1], "mention"), answers=real.YN if yes else real.YN[::-1], twin=f"long{i}/{w}/{1 - flip}{about}",
                                    meta=dict(ids=[x["ids"][-T:] for x, _ in order], data="length", word=w, flip=flip, about=about, yes=yes)))
    return out


# ---- open question ------------------------------------------------------------------------------------------------------
def open_items(pool, n, seed=0):
    out = []
    for i, (g, _) in enumerate(pool.groups(n, 2, seed)):
        for flip in (0, 1):
            order = g[::-1] if flip else g
            for w in ("first", "last"):
                for about in (0, 1):
                    out.append(pool.item([x for x, _ in order], id=f"open{i}/{w}/{flip}{about}", cluster=f"open{i}", question=f"Describe the {w} image only, in one sentence.", answers=real.YN, twin=f"open{i}/{w}/{1 - flip}{about}",
                                         meta=dict(data="open", word=w, flip=flip, about=about, answer=g[about][1])))
    return out


@torch.inference_mode()
def write_sentences(run, items, path: Path, foreign, tokens=30):
    """The model's own sentence in three passes. No cache is used, since the edits work on full sequences."""
    eos, rows = {run.tok.eos_token_id, run.tok.convert_tokens_to_ids("<|im_end|>")}, []
    todo = [i for i in items if i.meta["about"] == 0]
    for it in todo:
        base = run.encode(it); n0 = len(base["ids"]) - base["n"]
        said = {}
        for c in ("usual", "reset free", "foreign"):
            ids = base["ids"][:n0]
            for _ in range(tokens):
                rec = dict(base, ids=ids, bounds=[*base["bounds"][:-1], len(ids)])
                batch, b = run.collate([rec]); own = {}
                prep = run.prepare(batch)
                plan = None if c == "usual" else Plan(b, {2: Edit(read=False)}) if c == "reset free" else Plan(b, {2: Edit(donor_read="foreign:end1")}, donor=foreign)
                t = run.forward(prep, plan)[0].argmax().item()
                if t in eos:
                    break
                ids = torch.cat([ids, torch.tensor([t], dtype=ids.dtype)])
            said[c] = run.tok.decode(ids[n0:]).strip()
        rows.append(dict(id=it.id, cluster=it.cluster, word=it.meta["word"], flip=it.meta["flip"], said=said)); print("  sentences:", len(rows), "/", len(todo), said, flush=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


# ---- reading the results ------------------------------------------------------------------------------------------------
def boot(f, *a, n=2000):
    r, m = np.random.default_rng(0), len(a[0])
    v = [f(*(x[i] for x in a)) for i in (r.integers(0, m, m) for _ in range(n))]
    return float(f(*a)), *map(float, np.quantile(v, [.025, .975]))


def signals(path, conds, open_=False):
    """Per pair, word and condition: H. For yes and no the margin is right minus wrong, so H is its mean. For sentences it is the named sentence minus the other."""
    T = collections.defaultdict(dict)
    for ln in path.read_text().splitlines():
        r = json.loads(ln); T[r["cluster"]][r["combo"], r["word"], r["flip"], r["about"]] = r["margin"]
    cl = [c for c in T if len(T[c]) == 8 * len(conds)]
    def h(c, k, w):
        if not open_:
            return sum(T[c][k, w, x, a] for x in (0, 1) for a in (0, 1)) / 4
        named = lambda x: x if w == "first" else 1 - x                       # flip 0: input 0 stands first
        return sum(T[c][k, w, x, named(x)] - T[c][k, w, x, 1 - named(x)] for x in (0, 1)) / 4
    return {k: np.array([[h(c, k, w) for w in ("first", "last")] for c in cl]) for k in conds}, cl


def read(path, conds, tag, open_=False):
    H, cl = signals(path, conds, open_)
    if len(cl) < 3:
        return [f"{tag} | too few complete pairs"], {}
    u, pm = H["usual"].mean(1), lambda t: f"{t[0]:+.2f} [{t[1]:+.2f},{t[2]:+.2f}]"
    rel = lambda f: {k: boot(lambda a, b: a.mean() / b.mean(), f(H[k]), u) for k in conds}
    S, D = rel(lambda h: h.mean(1)), rel(lambda h: (h[:, 1] - h[:, 0]) / 2)
    R = {k: [100 * float((H[k][:, j] > 0).mean()) for j in (0, 1)] + [100 * float((H[k] > 0).all(1).mean())] for k in conds}
    ok = R["usual"][2] >= 60 and S["usual"][0] > 0 and boot(np.mean, u)[1] > 0
    L = [f"{tag} | pairs {len(cl)} | {'FOLLOWS' if ok else 'DOES NOT FOLLOW'} both words ({R['usual'][2]:.0f}%) | usual signal {u.mean():.2f}"]
    L += [f"  {k:11s} signal {pm(S[k])}  lean {pm(D[k])}  first {R[k][0]:3.0f}%  last {R[k][1]:3.0f}%  both {R[k][2]:3.0f}%" for k in conds]
    for nm, ex, off in (("attention", "exch A", "cut A"), ("marks", "exch S", "reset kept"), ("marks, question's state recomputed", "exch S", "reset free")):
        if ex in H and off in H:
            e = boot(lambda a, x, z: (a.mean() - (x.mean() + z.mean()) / 2) / z.mean(), H[off].mean(1), H[ex].mean(1), u)
            L.append(f"  EXCESS {nm}: {pm(e)} {'EXCESS' if e[2] < 0 else 'less than its share' if e[1] > 0 else 'none'}")
    if "foreign" in H:
        s = S["foreign"]; L.append("  FOREIGN " + ("restores" if s[0] >= .75 and s[1] > .65 and R["foreign"][2] >= R["usual"][2] - 10 else "does not restore" if s[0] <= .25 and s[2] < .35 else "partial"))
    got = [r for r in "SAPQ" if f"exch {r}" in H]
    if len(got) == 4 or got == ["A", "P"]:
        L.append("  SHARES " + "  ".join(f"{r} {100 * (1 - S['exch ' + r][0]) / 2:.0f}%" for r in got))
    return L, dict(conds=list(conds), clusters=cl, H=[[[round(float(H[k][i, j]), 4) for k in conds] for j in (0, 1)] for i in range(len(cl))])


def words(t):
    return {w for w in re.findall("[a-z]+", t.lower()) if w not in STOP and len(w) > 2}


def read_sentences(path, facts):
    n = collections.Counter()
    for r in map(json.loads, path.read_text().splitlines()):
        a, b = facts[r["cluster"]]; first, second = (b, a) if r["flip"] else (a, b)
        for c, t in r["said"].items():
            x, y = len(words(t) & words(first)), len(words(t) & words(second))
            n[c, r["word"], "first image" if x > y else "second image" if y > x else "tie"] += 1
    return [f"  SENTENCES {c}, asked for {w}: " + ", ".join(f"{k} {n[c, w, k]}" for k in ("first image", "second image", "tie")) for c in ("usual", "reset free", "foreign") for w in ("first", "last")]


def main():
    p = argparse.ArgumentParser(description="further tests, see EXTRA.md")
    p.add_argument("--model", required=True)
    p.add_argument("--tests", nargs="*", default=["removal", "length", "open"], choices=list(CONDS))
    p.add_argument("--data", nargs="*", default=["docci", "mention", "squad"])
    p.add_argument("--lengths", nargs="*", type=int, default=list(LENGTHS))
    p.add_argument("--pairs", type=int, default=0, help="0 = as registered")
    p.add_argument("--sentences", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--out", default="results_extra")
    a = p.parse_args()
    run, lines, size = Run(a.model, a.batch_size, getattr(torch, a.dtype)), [], a.model.rstrip("/").split("/")[-1]
    conds = CONDS if run.recurrent else PLAIN
    def finish(d, name, conds, tag, **kw):
        L, js = read(d / f"{name}.jsonl", conds, tag, **kw)
        (d / f"{name}.json").write_text(json.dumps(js, separators=(",", ":"))); lines.extend(L); print("\n".join(L), flush=True)
        (Path(a.out) / f"{size}_{'_'.join(a.tests)}.txt").write_text("\n".join(lines) + "\n")
    for t in a.tests:
        if t == "removal":
            for data in a.data:
                d = Path(a.out) / size / f"removal_{data}"; d.mkdir(parents=True, exist_ok=True)
                pool = real.Pool(data, 0, run.tok)
                sweep(run, pool.pairs(a.pairs or 200, 0, ("first", "last"), content=False), conds[t], d / "removal.jsonl", {})
                finish(d, "removal", conds[t], f"{size} removal {data} {a.dtype}"); run._pix.clear()
        elif t == "length":
            pairs, spare = long_pairs(run, a.pairs or 100, Path(real.ROOT) / "squad")
            for T in a.lengths:
                d = Path(a.out) / size / f"length_{T}"; d.mkdir(parents=True, exist_ok=True)
                items, bs = long_items(pairs, T), run.bs
                run.bs = max(1, bs if T <= 96 else bs // 2 if T <= 384 else bs // 4)
                far = Item(segments=(), id="far", cluster="far", question=real.ask("passage", "first", spare["facts"][0], "mention"), answers=real.YN, meta=dict(ids=[spare["ids"][-T:]] * 2))
                sweep(run, items, conds[t], d / "length.jsonl", state_of(run, far) if run.recurrent else {}); run.bs = bs
                finish(d, "length", conds[t], f"{size} length {T} {a.dtype}")
        else:
            d = Path(a.out) / size / "open"; d.mkdir(parents=True, exist_ok=True)
            pool = real.Pool("docci", 0, run.tok)
            items, foreign = open_items(pool, a.pairs or 200), state_of(run, pool.fixed_item(2)) if run.recurrent else {}
            sweep(run, items, conds[t], d / "open.jsonl", foreign, score="sentence")
            finish(d, "open", conds[t], f"{size} open {a.dtype}", open_=True)
            some = [i for i in items if run.recurrent and int(i.cluster[4:]) < a.sentences]
            if some:
                write_sentences(run, some, d / "sentences.jsonl", foreign)
                facts = collections.defaultdict(dict)
                for i in some:
                    facts[i.cluster][i.meta["about"]] = i.meta["answer"]
                L = read_sentences(d / "sentences.jsonl", {k: (v[0], v[1]) for k, v in facts.items()})
                lines.extend(L); print("\n".join(L)); (Path(a.out) / f"{size}_{'_'.join(a.tests)}.txt").write_text("\n".join(lines) + "\n")
            run._pix.clear()
    print("==== SEND THIS TEXT ====\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
