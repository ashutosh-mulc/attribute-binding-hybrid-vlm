"""The same combinations for any text hybrid whose layers keep no positions (Granite 4.0-H with Mamba-2, OLMo-Hybrid with
Gated DeltaNet). Nothing inside the model is patched: each block of the prompt is computed with a cache that is put together
from saved parts, so the edits need only the public cache of the transformers library.

    S  which saved recurrent state (with its convolution buffer) an input starts from
    A  which input finds the other one's keys and values in its cache
    Q  from which saved recurrent state the question goes on
Without positions, the order of keys and values in a cache does not matter, so P does not exist here.
"""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .cache import resolve
from .combos import _row, _todo


def is_text_hybrid(name):
    return AutoConfig.from_pretrained(resolve(name)).model_type in ("granitemoehybrid", "olmo_hybrid")


def short_blocks(model, n=64):
    """The plain Mamba-2 code fills every input up to blocks of 256 tokens, also a question of 30. Blocks of 64 give the same result
    (Granite 4.0-H 1B: within 0.00004 logits) for a fraction of the work. Models without Mamba layers are not changed."""
    for m in model.modules():
        if "Mamba" in type(m).__name__ and getattr(m, "chunk_size", 0) > n:
            m.chunk_size = n


class Text:
    recurrent = True

    def __init__(self, name, dtype=torch.float32):
        name = resolve(name)
        self.tok = AutoTokenizer.from_pretrained(name)
        many = torch.cuda.device_count() > 1
        # Mixture of experts (Granite 4.0-H Tiny, Small): the default reads a GPU value that torch 2.7.1 lacks, batched_mm copies weights for every token. Other models refuse the argument.
        moe = dict(experts_implementation="grouped_mm") if getattr(AutoConfig.from_pretrained(name), "num_local_experts", 0) else {}
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation="sdpa", **moe, **(dict(device_map="auto") if many else {})).eval()
        short_blocks(self.model)
        if torch.cuda.is_available() and not many:
            self.model.cuda()
        self.dev = self.model.get_input_embeddings().weight.device
        inner = self.model.model
        assert getattr(inner, "rotary_emb", None) is None, "this model has positions; the cache route would be wrong"

    def ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    def blocks(self, it):
        hole = "@@BODY@@"
        pre, post = self.tok.apply_chat_template([dict(role="user", content=hole)], tokenize=False, add_generation_prompt=True).split(hole)
        gap = self.ids("\n\n")
        a, b = (self.ids(x)[0] for x in it.answers)
        assert a != b
        return self.ids(pre), [self.ids(p)[: it.cut] + gap for p in it.segments], self.ids(it.question + post), (a, b)

    def step(self, ids, kv=(), state=None):
        """Compute one block. kv: saved blocks it can attend to. state: the saved block whose final state it starts from."""
        x = torch.tensor(ids, device=self.dev)
        x = x if x.dim() == 2 else x[None]
        n, cache, past = x.shape[0], DynamicCache(config=self.model.config), 0
        fit = lambda t: t if t.shape[0] == n else t.expand(n, *t.shape[1:])
        for l, layer in enumerate(cache.layers):
            if hasattr(layer, "recurrent_states"):
                if state is not None:
                    conv, rec = (fit(t).clone() for t in state[l])
                    layer.lazy_initialization(conv_states=conv); layer.lazy_initialization(recurrent_states=rec)
                    layer.conv_states[0].copy_(conv); layer.recurrent_states[0].copy_(rec); layer.has_previous_state[0] = True
            elif kv:
                layer.update(torch.cat([fit(s[l][0]) for s in kv], -2), torch.cat([fit(s[l][1]) for s in kv], -2))
                past = layer.get_seq_length()
        out = self.model(input_ids=x, cache=cache, use_cache=True, logits_to_keep=1)
        save = [(y.conv_states[0].clone(), y.recurrent_states[0].clone()) if hasattr(y, "recurrent_states") else (y.keys[:, :, past:].clone(), y.values[:, :, past:].clone()) for y in cache.layers]
        return out.logits[:, -1].float(), save


def _stack(snaps):
    return [tuple(torch.cat(t) for t in zip(*layer)) for layer in zip(*snaps)]


CELLS = list(itertools.product((0, 1), repeat=3))        # S, A, Q


@torch.inference_mode()
def run_combos_text(run: Text, items, path: Path):
    todo = {i.id for i in _todo(path, items, len(CELLS))}
    by, pairs = {i.id: i for i in items}, {}
    for it in items:
        if it.meta["flip"] == 0 and (it.id in todo or it.twin in todo):
            pairs.setdefault(it.cluster, []).append(it)
    t0 = time.time()
    with path.open("a") as f:
        for i, (c, its) in enumerate(pairs.items()):
            pre, (A, B), _, _ = run.blocks(its[0])
            _, p = run.step(pre)
            _, a0 = run.step(A, [p], p)                    # A first, as in the prompt A B
            _, b1 = run.step(B, [p, a0], a0)               # B second
            _, b0 = run.step(B, [p], p)                    # B first, as in the prompt B A
            _, a1 = run.step(A, [p, b0], b0)
            _, a_s = run.step(A, [p], b0); _, b_s = run.step(B, [p, a_s], p)        # states exchanged, attention as in A B
            _, b_a = run.step(B, [p], a0); _, a_a = run.step(A, [p, b_a], p)        # attention exchanged, states as in A B
            cell = {(0, 0): (a0, b1), (1, 1): (a1, b0), (1, 0): (a_s, b_s), (0, 1): (a_a, b_a)}
            kv = _stack([[tuple(torch.cat([p[l][j], x[l][j], y[l][j]], -2) for j in (0, 1)) if not _is_state(run, l) else p[l] for l in range(len(p))]
                         for s, a, q in CELLS for x, y in [cell[s, a]]])
            end = _stack([[(a1 if q else b1)[l] for l in range(len(p))] for s, a, q in CELLS])
            for it in its:
                _, _, qn, cand = run.blocks(it)
                lg, _ = run.step([qn] * len(CELLS), [kv], end)
                m = (lg[:, cand[0]] - lg[:, cand[1]]).tolist()
                tw = by[it.twin]
                whole = []                                  # both prompts read in one ordinary pass: an independent check
                for x, y in ((A, B), (B, A)):
                    w, _ = run.step(pre + x + y + qn)
                    whole.append((w[0, cand[0]] - w[0, cand[1]]).item())
                for (s, a, q), v in zip(CELLS, m):
                    f.write(_row(it, f"{s}{a}-{q}", v, **({"other_prompt": -whole[1]} if s + a + q == 3 else {"one_pass": whole[0]} if s + a + q == 0 else {})))
                for (s, a, q), v in zip(CELLS, m):          # the reversed prompt: the same cells, counted from the other side
                    f.write(_row(tw, f"{1 - s}{1 - a}-{1 - q}", -v, **({"other_prompt": whole[0]} if s + a + q == 0 else {"one_pass": -whole[1]} if s + a + q == 3 else {})))
            f.flush()
            if i % 10 == 9 or i + 1 == len(pairs):
                print(f"  combos: {i + 1}/{len(pairs)} pairs, {time.time() - t0:.0f}s", flush=True)


@torch.inference_mode()
def run_locate_text(run: Text, items, path: Path):
    """The second input is read from the first one's state (1), from the prefix state (0) or from the state of another pair's input (o).
    First letter: the run that its stored keys and values come from. Second letter: the run that the question's starting state comes from."""
    todo = {i.id for i in _todo(path, items, 5)}
    pairs = {}
    for it in items:
        pairs.setdefault(it.cluster, []).append(it)
    cells, t0, names = [("1", "1"), ("1", "0"), ("0", "1"), ("0", "0"), ("o", "o")], time.time(), list(pairs)
    with path.open("a") as f:
        for i, c in enumerate(names):
            its = [it for it in pairs[c] if it.id in todo]
            if not its:
                continue
            pre, _, _, _ = run.blocks(its[0]); _, p = run.step(pre)
            _, o = run.step(run.blocks(pairs[names[(i + 1) % len(names)]][0])[1][0], [p], p)
            for flip in (0, 1):
                mine = [it for it in its if it.meta["flip"] == flip]
                if not mine:
                    continue
                _, (x, y), _, _ = run.blocks(mine[0])
                _, x0 = run.step(x, [p], p)
                second = {k: run.step(y, [p, x0], start)[1] for k, start in (("1", x0), ("0", p), ("o", o))}
                kv = _stack([[tuple(torch.cat([p[l][j], x0[l][j], second[a][l][j]], -2) for j in (0, 1)) if not _is_state(run, l) else p[l] for l in range(len(p))] for a, _ in cells])
                end = _stack([second[b] for _, b in cells])
                for it in mine:
                    _, (x2, y2), qn, cand = run.blocks(it)
                    assert (x2, y2) == (x, y)
                    lg, _ = run.step([qn] * len(cells), [kv], end); w, _ = run.step(pre + x + y + qn)
                    for (a, b), v in zip(cells, (lg[:, cand[0]] - lg[:, cand[1]]).tolist()):
                        f.write(_row(it, a + b, v, **({"one_pass": (w[0, cand[0]] - w[0, cand[1]]).item()} if a + b == "11" else {})))
            f.flush()
            if i % 10 == 9 or i + 1 == len(names):
                print(f"  locate: {i + 1}/{len(names)} pairs, {time.time() - t0:.0f}s", flush=True)


def _is_state(run, l):
    return run.model.config.layer_types[l] in ("mamba", "linear_attention")
