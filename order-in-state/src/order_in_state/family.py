"""Models of other families, see EXTRA.md (Other families): one route at a time, all combinations, longer inputs.

    hybrids without positions   nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 (Mamba-2), allenai/Olmo-Hybrid-Instruct-DPO-7B (Gated DeltaNet), Granite 4.0-H
    attention only              allenai/Olmo-3-7B-Instruct, the attention-only twin of Olmo Hybrid. google/gemma-4-E4B-it, also on photographs

    python -m order_in_state.family --model nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 --dtype float32

Nothing inside a model is patched. Every block of the prompt (prefix, input 1, input 2, question) is computed with a cache that is
put together from saved parts, as in cached.py. Here the blocks also carry their positions, so that attention-only models fit in.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, DynamicCache

from . import real
from .cache import resolve
from .cached import short_blocks
from .combos import _row, _todo
from .extra import LENGTHS, boot, long_items, long_pairs, read

CELLS = ["".join(c) for n in range(4) for c in itertools.combinations("SAQ", n)]                       # which routes are exchanged
HYBRID = tuple("usual" if not c else f"exch {c}" for c in CELLS) + ("reset kept", "reset free", "foreign kept", "foreign", "cut A")
PLAIN = ("usual", "exch A", "exch P", "exch AP", "cut A", "cut A, exch P", "all closed")


SOFT = 140        # tokens per photograph in Gemma 4: 121 for a square one, so that the whole prompt lies within its window of 512 tokens


class Seg(list):
    """Token ids of a block, with the photographs in it."""
    pix = ()

    def __add__(self, other):
        out = Seg(list(self) + list(other)); out.pix = (*self.pix, *getattr(other, "pix", ())); return out


class Blocks:
    """A model that is run block by block."""

    def __init__(self, name, dtype):
        name = resolve(name)
        self.tok, self.sees = AutoTokenizer.from_pretrained(name), getattr(AutoConfig.from_pretrained(name), "vision_config", None) is not None
        self.proc, self._pix, many = AutoProcessor.from_pretrained(name) if self.sees else None, {}, torch.cuda.device_count() > 1
        self.model = (AutoModelForImageTextToText if self.sees else AutoModelForCausalLM).from_pretrained(name, dtype=dtype, **({} if self.sees else dict(attn_implementation="sdpa")), **(dict(device_map="auto") if many else {})).eval()
        short_blocks(self.model)
        if torch.cuda.is_available() and not many:
            self.model.cuda()
        self.dev = self.model.get_input_embeddings().weight.device
        self.kind = ["state" if hasattr(x, "recurrent_states") else "kv" if hasattr(x, "keys") else "none" for x in DynamicCache(config=self.model.config).layers]
        cfg = self.model.config.get_text_config(); types = getattr(cfg, "layer_types", None) or ["full_attention"] * len(self.kind)
        types = ["mlp" if m == "reuse" else t for t, m in zip(types, getattr(cfg, "kv_sharing_modes", None) or types)]      # Gemma 4: late layers use the entries of earlier ones
        self.window = getattr(cfg, "sliding_window", None) if "sliding_attention" in types else None
        self.kind = ["none" if t in ("mlp", "moe") else k for t, k in zip(types, self.kind)]
        self.recurrent, self.positions = "state" in self.kind, any(n.endswith("rotary_emb") and "vision" not in n and "audio" not in n for n, _ in self.model.named_modules())
        assert not (self.recurrent and self.positions), "a hybrid with positions needs its own list of conditions"
        print("layers", {k: self.kind.count(k) for k in set(self.kind)}, "| positions", self.positions, "| window", self.window, flush=True)

    def ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def photo(self, im):
        """Token ids and pixels of one photograph."""
        if id(im) not in self._pix:
            e = self.proc.image_processor(images=[im], max_soft_tokens=SOFT, return_tensors="pt"); t = self.proc
            b = Seg(self.ids(t.boi_token + t.image_token * int(e["num_soft_tokens_per_image"][0]) + t.eoi_token)); b.pix = ((e["pixel_values"], e["image_position_ids"]),)
            self._pix[id(im)] = b, im                                # keeping im keeps its id unique
        return self._pix[id(im)][0]

    def blocks(self, it):
        if it.images:
            text = self.proc.apply_chat_template([dict(role="user", content=[dict(type="image")] * 2 + [dict(type="text", text=it.question)])], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            pre, gap, post = text.split(self.proc.image_token)
            assert post.startswith(gap), (pre, gap, post)            # what stands between the photographs also follows the second one
            x = [self.photo(im) + self.ids(gap) for im in it.images]; a, b = (self.ids(t)[0] for t in it.answers)
            assert len(x[0]) == len(x[1]) and a != b
            return Seg(self.ids(pre)), x, Seg(self.ids(post[len(gap):])), (a, b)
        hole = "@@BODY@@"
        pre, post = self.tok.apply_chat_template([dict(role="user", content=hole)], tokenize=False, add_generation_prompt=True, enable_thinking=False).split(hole)
        gap = self.ids("\n\n")
        a, b = (self.ids(x)[0] for x in it.answers)
        assert a != b
        body = it.meta["ids"] if "ids" in it.meta else [self.ids(p)[: it.cut] for p in it.segments]
        assert len(body[0]) == len(body[1])
        return Seg(self.ids(pre)), [Seg(p) + gap for p in body], Seg(self.ids(it.question + post)), (a, b)

    def step(self, ids, kv=(), state=None, at=0):
        """Compute one block. kv: saved blocks it can attend to. state: the saved block whose final state it starts from. at: its first position."""
        x = torch.tensor(ids, device=self.dev)
        x = x if x.dim() == 2 else x[None]
        n, cache, past = x.shape[0], DynamicCache(config=self.model.config), 0
        fit = lambda t: t if t.shape[0] == n else t.expand(n, *t.shape[1:])
        for l, (layer, kind) in enumerate(zip(cache.layers, self.kind)):
            if kind == "state" and state is not None:
                conv, rec = (fit(t).clone() for t in state[l])
                layer.lazy_initialization(conv_states=conv); layer.lazy_initialization(recurrent_states=rec)
                layer.conv_states[0].copy_(conv); layer.recurrent_states[0].copy_(rec); layer.has_previous_state[0] = True
            elif kind == "kv" and kv:
                layer.update(torch.cat([fit(s[l][0]) for s in kv], -2), torch.cat([fit(s[l][1]) for s in kv], -2))
                past = layer.get_seq_length()
        pos = dict(position_ids=torch.arange(at, at + x.shape[1], device=self.dev)[None].expand(n, -1), attention_mask=torch.ones(n, past + x.shape[1], dtype=torch.long, device=self.dev)) if self.positions else {}
        if getattr(ids, "pix", ()):
            pos |= dict(pixel_values=torch.cat([v for v, _ in ids.pix]).to(self.dev, self.model.dtype), image_position_ids=torch.cat([i for _, i in ids.pix]).to(self.dev))
        assert self.window is None or past + x.shape[1] <= self.window, "the prompt is longer than the attention window"
        out = self.model(input_ids=x, cache=cache, use_cache=True, logits_to_keep=1, **pos)
        save = [(y.conv_states[0].clone(), y.recurrent_states[0].clone()) if k == "state" else (y.keys[:, :, past:].clone(), y.values[:, :, past:].clone()) if k == "kv" else None for y, k in zip(cache.layers, self.kind)]
        return out.logits[:, -1].float(), save

    def join(self, cells):
        """The entries that the question sees in every cell, and the state that it starts from."""
        rows = lambda per: [None if per[0][l] is None else tuple(torch.cat([s[l][j] for s in per]) for j in (0, 1)) for l in range(len(self.kind))]
        kv = rows([[tuple(torch.cat([s[l][j] for s in part], -2) for j in (0, 1)) if k == "kv" else None for l, k in enumerate(self.kind)] for *part, _ in cells])
        end = rows([[e[l] if k == "state" else None for l, k in enumerate(self.kind)] for *_, e in cells])
        return kv, end


def hybrid_cells(run, p, x, y, o):
    """Prompt x y. Every cell: prefix, entries of x, entries of y, state that the question starts from."""
    go = lambda ids, kv, st: run.step(ids, kv, st)[1]
    x0 = go(x, [p], p); y1 = go(y, [p, x0], x0); y0 = go(y, [p], p); x1 = go(x, [p, y0], y0)           # as in x y, and as in y x
    xs = go(x, [p], y0); ys = go(y, [p, xs], p); ya = go(y, [p], x0); xa = go(x, [p, ya], p)            # states exchanged, attention exchanged
    yr, yo = go(y, [p, x0], p), go(y, [p, x0], o)
    pair = {"": (x0, y1), "S": (xs, ys), "A": (xa, ya), "SA": (x1, y0)}
    out = {c: (p, *pair[c.replace("Q", "")], x1 if "Q" in c else y1) for c in CELLS}
    return [out[c] for c in CELLS] + [(p, x0, yr, y1), (p, x0, yr, yr), (p, x0, yo, y1), (p, x0, yo, yo), (p, x0, ya, ya)]


def plain_cells(run, p, x, y, _):
    a, b = len_of(run, p), len_of(run, p) + len(x)
    go = lambda ids, kv, at: run.step(ids, kv, None, at)[1]
    xa, ya, xb, yb = go(x, [p], a), go(y, [p], a), go(x, [p], b), go(y, [p], b)                            # alone, at the first or the second place
    return [(p, *c, None) for c in ((xa, go(y, [p, xa], b)), (go(x, [p, yb], a), yb), (xb, go(y, [p, xb], a)), (go(x, [p, ya], b), ya), (xa, yb), (xb, ya), (xa, ya))]


def len_of(run, block):
    return next(block[l][0].shape[-2] for l, k in enumerate(run.kind) if k == "kv")


@torch.inference_mode()
def sweep(run, items, path: Path):
    conds = HYBRID if run.recurrent else PLAIN
    todo, pairs, t0 = {i.id for i in _todo(path, items, len(conds))}, {}, time.time()
    for it in items:
        pairs.setdefault(it.cluster, []).append(it)
    names, gap = list(pairs), 0.0
    with path.open("a") as f:
        for i, c in enumerate(names):
            if not any(it.id in todo for it in pairs[c]):
                continue
            pre = run.blocks(pairs[c][0])[0]; _, p = run.step(pre)
            o = run.step(run.blocks(pairs[names[(i + 1) % len(names)]][0])[1][0], [p], p)[1] if run.recurrent else None      # an input of another pair
            for flip in (0, 1):
                mine = [it for it in pairs[c] if it.meta["flip"] == flip]
                x, y = run.blocks(mine[0])[1]
                cells = (hybrid_cells if run.recurrent else plain_cells)(run, p, x, y, o); kv, end = run.join(cells)
                for j, it in enumerate(mine):
                    _, xy, qn, cand = run.blocks(it)
                    assert xy == [x, y]
                    lg = run.step([qn] * len(cells), [kv], end if run.recurrent else None, len(pre) + len(x) + len(y))[0]
                    m, more = (lg[:, cand[0]] - lg[:, cand[1]]).tolist(), {}
                    if j == 0:                                  # the whole prompt in one ordinary pass: an independent check
                        w = run.step(pre + x + y + qn)[0][0]; more = dict(one_pass=(w[cand[0]] - w[cand[1]]).item()); gap = max(gap, abs(more["one_pass"] - m[0]))
                    for k, v in zip(conds, m):
                        assert math.isfinite(v), "not a number: use another --dtype"
                        f.write(_row(it, k, v, **(more if k == "usual" else {})))
            f.flush()
            if i % 10 == 9 or i + 1 == len(names):
                print(f"  {path.parent.name}: {i + 1}/{len(names)} questions, {time.time() - t0:.0f}s, blocks against one pass: {gap:.3f} logits", flush=True)


def shares(js):
    """Shapley shares of the reversal of the order signal, in %. H: pairs x words x conditions."""
    H, k = np.array(js["H"]).mean(1), {c: i for i, c in enumerate(js["conds"])}
    R = "SAQ" if "exch SAQ" in k else "AP"
    v = lambda s: H[:, k["exch " + "".join(r for r in R if r in s) if s else "usual"]]
    out = []
    for r in R:
        rest, tot = [q for q in R if q != r], 0
        for n in range(len(R)):
            for s in itertools.combinations(rest, n):
                tot = tot + math.factorial(n) * math.factorial(len(R) - n - 1) / math.factorial(len(R)) * (v(s) - v((*s, r)))
        b = boot(lambda a, u, w: 100 * a.mean() / (u.mean() - w.mean()), tot, v(()), v(tuple(R)))
        out.append(f"{r} {b[0]:.0f}% [{b[1]:.0f},{b[2]:.0f}]")
    return "  SHAPLEY " + "  ".join(out) + f"  | whole reversal {H[:, k['exch ' + R]].mean() / H[:, k['usual']].mean():+.2f}"


def main():
    a = argparse.ArgumentParser(description="other families, see EXTRA.md")
    a.add_argument("--model", required=True); a.add_argument("--data", nargs="*", default=["mention", "squad"], choices=["docci", "mention", "squad"]); a.add_argument("--lengths", nargs="*", type=int, default=list(LENGTHS))
    a.add_argument("--pairs", type=int, default=0, help="0 = as registered: 200, and 100 for the lengths"); a.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"]); a.add_argument("--out", default="results_family")
    a = a.parse_args()
    run, size, lines = Blocks(a.model, getattr(torch, a.dtype)), a.model.rstrip("/").split("/")[-1], []
    conds = HYBRID if run.recurrent else PLAIN
    def one(name, items):
        d = Path(a.out) / size / name; d.mkdir(parents=True, exist_ok=True)
        sweep(run, items, d / "family.jsonl")
        L, js = read(d / "family.jsonl", conds, f"{size} {name} {a.dtype}")
        if js:
            L.append(shares(js)); (d / "family.json").write_text(json.dumps(js, separators=(",", ":")))
        lines.extend(L); print("\n".join(L), flush=True); (Path(a.out) / f"{size}_{'_'.join(a.data) or 'length'}.txt").write_text("\n".join(lines) + "\n")
    for data in a.data:
        one(data, real.Pool(data, 0, run.tok).pairs(a.pairs or 200, 0, ("first", "last"), content=False))
    if a.lengths:
        pairs, _ = long_pairs(run, a.pairs or 100, Path(real.ROOT) / "squad")
        for T in a.lengths:
            if run.window and 2 * T + 100 > run.window:
                print(f"length {T} skipped: longer than the attention window of {run.window} tokens"); continue
            one(f"length_{T}", long_items(pairs, T))
    print("==== SEND THIS TEXT ====\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
