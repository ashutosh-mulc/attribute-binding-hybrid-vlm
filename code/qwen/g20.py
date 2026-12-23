"""E020: independent block prefill (position-independent caching) in a hybrid decoder, and a one-state repair
(experiments/E020-block-prefill/README.md).

A prompt is [chat prefix][block 1]..[block N][question]; a block is one image with its delimiters (format U) or
"Picture k: " plus the image (format L, the chat template's add_vision_id). Every image is encoded on its own.
Conditions. In all but `full`, a block is processed on its own: its attention sees only the chat prefix and itself
(`empty`: only itself). Its tokens keep the positions they have in the real prompt. What differs is the DeltaNet state
(recurrent matrices and convolution buffers) a block starts from:
  full    the ordinary forward pass (state and attention both run through all blocks)
  empty   every block starts from nothing (no state, no prefix), as LinearKV caches chunks (arXiv 2608.11231)
  prefix  every block starts from the state after the chat prefix
  warm    block 1 as in prefix, every later block from ONE generic state: the state after chat prefix + a fixed photo
  count   block k from the state after chat prefix + (k-1) fixed photos (differs from warm only for N >= 3)
  chain   block k from the state the previous block left (state chained, no attention between images)
The attention cache handed to the question is [prefix][block 1]..[block N]; its DeltaNet state is the last block's end
state (LinearKV's "last-block" choice). Questions are scored in one right-padded batch; padding comes after the scored
position, and every layer is causal, so it cannot change a score.
Arms (quadruple rows = the image asked about, columns = the item's two questions / captions, correct on the diagonal):
  ref      N = 2, the item's two images; asked slot 1 ("first") or 2 ("second", "last"). Both images fit both questions,
           so only the order word says which image is meant. Format U; format L asks about "Picture 1" / "Picture 2".
  content  N = 2, one of the item's images and an unrelated filler, asked about the item's image at slot 1 or 2: the
           question's content already says which image is meant. Format U.
  ref3     N = 3, the item's two images at slots (i, j), a filler at the third slot; asked slot i or j. Format U.
  alone    the single image, "first".
Identities (first --route-n items): I20_ids (spliced question ids equal the processor's, 0), I20_assemble (the cache put
together from slices of the full pass, the prefix included, scores as the full pass; same route), I20_prefix (the same
with the prefix computed in its own pass, as the block conditions do), I20_batch (batched vs one question at a time),
I20_plain (vs the plain forward), I20_rwmask (`prefix` for N = 2 vs the rewind plus image mask of E006's machinery) -
the last four compare different routes (DECISIONS.md D17).
"""
import argparse
import collections
import copy
import gc
import glob
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import harness as hz  # noqa: E402
import scenes  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import C0, describe, encode  # noqa: E402

FRESH = list(range(4000, 4300))  # twin seeds never used before this experiment
ORD = {1: "first", 2: "second", 3: "third"}
ASK = {"nb": {"ord": "Answer about the {o} image only. {q} Please answer yes or no.",
              "pic": "Answer about Picture {k} only. {q} Please answer yes or no."},
       "twins": {"ord": 'Does the {o} image show "{q}"? Please answer yes or no.',
                 "pic": 'Does Picture {k} show "{q}"? Please answer yes or no.'}}
C2 = ["full", "empty", "prefix", "warm", "chain"]
C3 = ["full", "empty", "prefix", "warm", "count", "chain"]
PAIRS3 = [(1, 2), (1, 3), (2, 3)]


class Blocks:
    def __init__(self, H, R, max_batch):
        self.H, self.R, self.max_batch = H, R, max_batch
        self.att = [i for i, t in enumerate(H.layer_types) if t == "full_attention"]
        self.lin = [i for i, t in enumerate(H.layer_types) if t == "linear_attention"]
        self.tok = H.proc.tokenizer
        self.emb = H.model.get_input_embeddings()
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    # ---------------- cache surgery ----------------
    def stack(self, caches, reps=1):
        """One cache whose batch rows are caches[0] x reps, caches[1] x reps, ..."""
        out = copy.deepcopy(caches[0])
        for i in self.att:
            for name in ("keys", "values"):
                t = torch.cat([getattr(c.layers[i], name) for c in caches], 0)
                setattr(out.layers[i], name, t.repeat_interleave(reps, 0) if reps > 1 else t)
        for i in self.lin:
            for name in ("recurrent_states", "conv_states"):
                t = torch.cat([getattr(c.layers[i], name)[0] for c in caches], 0)
                getattr(out.layers[i], name)[0] = t.repeat_interleave(reps, 0) if reps > 1 else t.clone()
        return out

    def row(self, cache, b):
        out = copy.copy(cache)
        out.layers = [copy.copy(l) for l in cache.layers]
        for i in self.att:
            for name in ("keys", "values"):
                setattr(out.layers[i], name, getattr(cache.layers[i], name)[b:b + 1].clone())
        for i in self.lin:
            for name in ("recurrent_states", "conv_states"):
                setattr(out.layers[i], name, {0: getattr(cache.layers[i], name)[0][b:b + 1].clone()})
            out.layers[i].cumulative_length_linear = cache.layers[i].cumulative_length_linear.clone()
        return out

    def slice_block(self, cache, a, b):
        """The attention entries [a, b) of a cache with batch size 1, per attention layer."""
        return {i: (cache.layers[i].keys[:, :, a:b], cache.layers[i].values[:, :, a:b]) for i in self.att}

    def assemble(self, pre, blocks, state):
        """[prefix entries][block entries...] with the DeltaNet states of `state`."""
        out = copy.deepcopy(state)
        for i in self.att:
            out.layers[i].keys = torch.cat([pre.layers[i].keys] + [kv[i][0] for kv in blocks], 2)
            out.layers[i].values = torch.cat([pre.layers[i].values] + [kv[i][1] for kv in blocks], 2)
        return out

    # ---------------- forwards ----------------
    @torch.no_grad()
    def fwd(self, cache, emb, pos, past, keep=None):
        q = emb.shape[1]
        self.R.offset = 0
        out = self.H.model(inputs_embeds=emb, position_ids=pos, cache=cache, use_cache=True,
                           logits_to_keep=1 if keep is None else keep,
                           attention_mask={"full_attention": self.R.mask(past, q), "linear_attention": None})
        return out.cache, out.logits

    def block(self, pre, starts, emb, pos, s, e):
        """Block [s, e) alone after the chat prefix, once per DeltaNet start state; returns [(entries, end cache)]."""
        c = self.stack([self.H.mix_cache(pre, st, "gdn") for st in starts])
        B = len(starts)
        c, _ = self.fwd(c, emb[:, s:e].expand(B, -1, -1), pos[:, :, s:e].expand(-1, B, -1), C0)
        rows = [self.row(c, b) for b in range(B)]
        return [(self.slice_block(r, C0, C0 + e - s), r) for r in rows]

    def block_empty(self, emb, pos, s, e):
        c, _ = self.fwd(None, emb[:, s:e], pos[:, :, s:e], 0)
        return self.slice_block(c, 0, e - s), c

    @torch.no_grad()
    def ask(self, caches, qids, p0, single=False):
        """scores[c][t] = logit(Yes) - logit(No) after question t on cache c; right-padded batches."""
        T, lens = len(qids), [len(x) for x in qids]
        out = np.full((len(caches), T), np.nan)
        if single:
            for c, cache in enumerate(caches):
                for t, ids in enumerate(qids):
                    x = torch.tensor([ids], device=self.H.device)
                    p = p0 + torch.arange(len(ids), device=self.H.device)[None, None].expand(3, 1, -1)
                    past = cache.layers[self.att[0]].keys.shape[2]
                    _, lg = self.fwd(copy.deepcopy(cache), self.emb(x), p, past)
                    l = lg[0, -1].float()
                    out[c, t] = float(l[self.H.yes] - l[self.H.no])
            return out
        L = max(lens)
        ids = torch.tensor([x + [self.pad] * (L - len(x)) for x in qids], device=self.H.device)
        e = self.emb(ids)
        n = max(1, self.max_batch // T)
        for a in range(0, len(caches), n):
            part = caches[a:a + n]
            past = part[0].layers[self.att[0]].keys.shape[2]
            assert all(c.layers[self.att[0]].keys.shape[2] == past for c in part)
            B = len(part) * T
            keep = torch.tensor([[l - 1] for l in lens] * len(part), device=self.H.device)
            p = p0 + torch.arange(L, device=self.H.device)[None, None].expand(3, B, -1)
            _, lg = self.fwd(self.stack(part, T), e.repeat(len(part), 1, 1), p, past, keep)
            lg = lg[:, 0].float()
            out[a:a + n] = (lg[:, self.H.yes] - lg[:, self.H.no]).reshape(len(part), T).cpu().numpy()
        return out

    # ---------------- one layout ----------------
    def layout(self, imgs, feats, text, label):
        """Embeddings, positions, block bounds and the first question position of a prompt with these images."""
        H = self.H
        enc = encode(H, imgs, text, label)
        emb, pos = H.embed(enc, feats)
        ends = [e + 1 for _, e in H.image_spans(enc)]
        starts = [C0] + ends[:-1]
        ids = enc["input_ids"][0]
        for s, (vs, _) in zip(starts, H.image_spans(enc)):
            assert int(ids[vs - 1]) == H.cfg.vision_start_token_id and (vs - 1 - s == (5 if label else 0)), (s, vs, label)
        eN = ends[-1]
        p0 = pos[:, 0, eN]
        assert int(p0.min()) == int(p0.max())
        assert torch.equal(pos[:, 0, eN:], (p0[0] + torch.arange(ids.shape[0] - eN, device=pos.device))[None].expand(3, -1))
        assert self.qids(text) == ids[eN:].tolist(), "spliced question ids differ from the processor's"
        return {"enc": enc, "emb": emb, "pos": pos, "blocks": list(zip(starts, ends)), "eN": eN, "p0": int(p0[0]),
                "tail": ids[eN:].tolist()}

    def qids(self, text):
        """Ids of everything after the last <|vision_end|> (a special token, so the text after it is tokenized alone)."""
        t = self.H.prompt(1, text)
        tail = t[t.rindex("<|vision_end|>") + len("<|vision_end|>"):]
        return self.tok.encode(tail, add_special_tokens=False)

    def caches(self, g, donors, conds):
        """{condition: cache at the end of the last block}."""
        R, emb, pos, blocks = self.R, g["emb"], g["pos"], g["blocks"]
        pre = R.run(None, emb, pos, 0, C0)[0]
        out = {}
        if "full" in conds:
            out["full"] = R.run(None, emb, pos, 0, g["eN"])[0]
        ent = {c: [] for c in conds if c != "full"}
        last = {}
        for k, (s, e) in enumerate(blocks, 1):
            if "empty" in ent:
                kv, last["empty"] = self.block_empty(emb, pos, s, e)
                ent["empty"].append(kv)
            names, st = [], []
            for c in ("prefix", "warm", "count", "chain"):
                if c not in ent:
                    continue
                start = pre if (k == 1 or c == "prefix") else donors[0] if c == "warm" else donors[k - 2] if c == "count" \
                    else last["chain"]
                names.append(c)
                st.append(start)
            if k == 1:  # every condition starts block 1 from the chat prefix: run it once
                kv, end = self.block(pre, st[:1], emb, pos, s, e)[0]
                res = [(kv, end)] * len(names)
            else:
                res = self.block(pre, st, emb, pos, s, e)
            for c, (kv, end) in zip(names, res):
                ent[c].append(kv)
                last[c] = end
        for c in ent:
            out[c] = self.assemble(pre, ent[c], last[c])
        return out, pre


def identities(B, g, donors, imgs, feats, text, label, caches, pre):
    H, R = B.H, B.R
    q = [B.qids(text)]
    assert q[0] == g["tail"], "question ids differ from the processor's"
    full = caches["full"]
    v_full = B.ask([full], q, g["p0"], single=True)[0, 0]
    parts = [B.slice_block(full, s, e) for s, e in g["blocks"]]
    head = B.row(full, 0)  # the chat prefix's entries, cut from the full pass as the blocks are
    for i in B.att:
        head.layers[i].keys, head.layers[i].values = head.layers[i].keys[:, :, :C0], head.layers[i].values[:, :, :C0]
    v_as = B.ask([B.assemble(head, parts, full)], q, g["p0"], single=True)[0, 0]
    v_pre = B.ask([B.assemble(pre, parts, full)], q, g["p0"], single=True)[0, 0]  # prefix computed on its own
    v_pl = H.score_feats(g["enc"], feats)
    (s1, e1), (s2, e2) = g["blocks"][:2]
    A = R.run(None, g["emb"], g["pos"], 0, e1)[0]
    m = R.mask(e1, e2 - s2, rows=list(range(e2 - s2)), cols=(C0, e1))
    c = R.run(H.mix_cache(A, pre, "gdn"), g["emb"], g["pos"], s2, e2, mask=m)[0]
    out = {"I20_ids": 0.0, "I20_assemble": abs(v_full - v_as), "I20_prefix": abs(v_full - v_pre),
           "I20_plain": abs(v_full - v_pl)}
    if len(g["blocks"]) == 2:
        out["I20_rwmask"] = abs(B.ask([c], q, g["p0"], single=True)[0, 0]
                                - B.ask([caches["prefix"]], q, g["p0"], single=True)[0, 0])
    return out


def load_nb(root, split):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(root, "**", f"{split}.parquet"), recursive=True))
    assert len(files) == 1, (split, files)
    return pq.read_table(files[0]).to_pylist()


def png(b):
    return Image.open(io.BytesIO(b)).convert("RGB")


def items_of(data, split, start, n, root):
    """Yields (id, [image 0, image 1], [text 0, text 1])."""
    if data == "nb":
        rows = load_nb(root, split)[start:start + n]
        out = [(r["index"], lambda r=r: [png(r["image_0"]), png(r["image_1"])], [r["question_0"], r["question_1"]])
               for r in rows]
    else:
        seeds = (scenes.DEV if split == "dev" else FRESH)[start:start + n]
        out = []
        for s in seeds:
            sc = scenes.scene(s)
            out.append((s, lambda sc=sc: list(scenes.images(sc)), [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]))
    assert len(out) == n, (len(out), n)
    return out


def run_job(job, root, out_dir, route_n, max_batch):
    model, dtype, data, split, start, n, n3 = job
    print("JOB", job, flush=True)
    H = hz.Harness(model, dtype, "cuda")
    R = Runner(H)
    B = Blocks(H, R, max_batch)
    # donors: two photographs fixed before the run (NaturalBench dev items 0 and 1, image 0), for every dataset
    dn = [png(r["image_0"]) for r in load_nb(root, "dev")[:2]]
    df = [H.features([im])[0] for im in dn]
    dt = 'Does the first image show "x"? Please answer yes or no.'
    g1, g2 = B.layout(dn[:1], df[:1], dt, False), B.layout(dn, df, dt, False)
    donors = [R.run(None, g1["emb"], g1["pos"], 0, g1["eN"])[0], R.run(None, g2["emb"], g2["pos"], 0, g2["eN"])[0]]
    items = items_of(data, split, start, n, root)
    A = ASK[data]
    o = lambda k, q, w=None: A["ord"].format(o=w or ORD[k], q=q)
    S = collections.defaultdict(list)
    ident = collections.defaultdict(float)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    nxt = None
    first = None
    for i, (iid, get, qs) in enumerate(items):
        if nxt is None:
            ims = get()
            fs = [H.features([im])[0] for im in ims]
            first = (ims[0], fs[0])
        else:
            ims, fs = nxt
        if i + 1 < len(items):
            ni = items[i + 1][1]()
            nxt = (ni, [H.features([im])[0] for im in ni])
            fil, ff = nxt[0][0], nxt[1][0]
        else:
            fil, ff = first
        m = collections.defaultdict(lambda: [[np.nan, np.nan], [np.nan, np.nan]])

        # alone
        for x in (0, 1):
            g = B.layout([ims[x]], [fs[x]], o(1, qs[0]), False)
            c = R.run(None, g["emb"], g["pos"], 0, g["eN"])[0]
            m["alone"][x] = B.ask([c], [B.qids(o(1, q)) for q in qs], g["p0"])[0].tolist()
        # ref, N = 2
        for label, tag in ((False, "U"), (True, "L")):
            for r in (0, 1):
                a, b = r, 1 - r  # image at slot 1, slot 2
                texts = ([(1, "first", A["pic"].format(k=1, q=q)) for q in qs] + [(2, "second", A["pic"].format(k=2, q=q)) for q in qs]
                         if label else [(1, "first", o(1, q)) for q in qs] + [(2, "second", o(2, q)) for q in qs]
                         + [(2, "last", o(2, q, "last")) for q in qs])
                g = B.layout([ims[a], ims[b]], [fs[a], fs[b]], texts[0][2], label)
                caches, pre = B.caches(g, donors, C2)
                sc = B.ask([caches[c] for c in C2], [B.qids(t[2]) for t in texts], g["p0"])
                for ci, c in enumerate(C2):
                    for t, (slot, w, _) in enumerate(texts):
                        m[f"ref|{tag}|{w}|{c}"][a if slot == 1 else b][t % 2] = sc[ci, t]
                if i < route_n and r == 0:
                    for k, v in identities(B, g, donors, [ims[a], ims[b]], [fs[a], fs[b]], texts[0][2], label, caches, pre).items():
                        ident[k] = max(ident[k], float(v))
                    one = B.ask([caches["warm"]], [B.qids(texts[2][2])], g["p0"], single=True)[0, 0]
                    ident["I20_batch"] = max(ident["I20_batch"], abs(float(one) - sc[C2.index("warm"), 2]))
        # content, N = 2
        for x in (0, 1):
            for slot in (1, 2):
                two = [(ims[x], fs[x]), (fil, ff)]
                two = two if slot == 1 else two[::-1]
                g = B.layout([t[0] for t in two], [t[1] for t in two], o(slot, qs[0]), False)
                caches, _ = B.caches(g, donors, C2)
                sc = B.ask([caches[c] for c in C2], [B.qids(o(slot, q)) for q in qs], g["p0"])
                for ci, c in enumerate(C2):
                    m[f"content|{ORD[slot]}|{c}"][x] = sc[ci].tolist()
        # ref3, N = 3
        if i < n3:
            for (si, sj) in PAIRS3:
                for r in (0, 1):
                    at = {si: r, sj: 1 - r}
                    three = [(ims[at[k]], fs[at[k]]) if k in at else (fil, ff) for k in (1, 2, 3)]
                    texts = [(s, o(s, q)) for s in (si, sj) for q in qs]
                    g = B.layout([t[0] for t in three], [t[1] for t in three], texts[0][1], False)
                    caches, _ = B.caches(g, donors, C3)
                    sc = B.ask([caches[c] for c in C3], [B.qids(t[1]) for t in texts], g["p0"])
                    for ci, c in enumerate(C3):
                        for t, (s, _) in enumerate(texts):
                            m[f"ref3|{si}{sj}|{ORD[s]}|{c}"][at[s]][t % 2] = sc[ci, t]
        for k, v in m.items():
            S[k].append(v)
        if i == 0:
            print("identities", dict(ident), "peak GB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True)
        if i < 3 or i % 10 == 9:
            print(f"item {i + 1}/{n}  {time.time() - t0:.0f}s", flush=True)

    def sha(p):
        p = os.path.join(HERE, p)
        return hashlib.sha256(open(p, "rb").read()).hexdigest()
    res = {"model": model, "dtype": dtype, "data": data, "split": split, "start": start, "n": n, "n3": n3,
           "ids": [int(it[0]) for it in items], "conds2": C2, "conds3": C3, "ask": A, "env": hz.env_info(__file__),
           "sha256": {f: sha(f) for f in ("g20.py", "g10.py", "g5.py", "harness.py", "scenes.py")},
           "donor": "NaturalBench dev items 0, 1 (image_0)", "identity": dict(ident),
           "s_per_item": (time.time() - t0) / n, "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
           "state_mb": sum(donors[0].layers[i].recurrent_states[0].numel() * 4 + donors[0].layers[i].conv_states[0].numel()
                           * donors[0].layers[i].conv_states[0].element_size() for i in B.lin) / 2 ** 20,
           "finite": bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values())),
           "scores": {k: np.asarray(v, float).tolist() for k, v in S.items()},
           "describe": {k: describe(v) for k, v in S.items()}}
    name = f"g20_{model.split('/')[-1]}_{data}_{split}.json"
    json.dump(res, open(os.path.join(out_dir, name), "w"), indent=1, default=hz.jsonable)
    print("saved", name, "identity", res["identity"], "finite", res["finite"], "s/item", round(res["s_per_item"], 1),
          "peak GB", round(res["peak_gb"], 2), flush=True)
    del H, R, B, donors
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="model:dtype:data:split:start:n:n3, comma separated, run in order")
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--route-n", type=int, default=5)
    ap.add_argument("--max-batch", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for j in a.jobs.split(","):
        mod, dt, data, split, start, n, n3 = j.split(":")
        run_job((mod, dt, data, split, int(start), int(n), int(n3)), a.data, a.out, a.route_n, a.max_batch)
    print("done", a.out, flush=True)  # gate and rules are computed locally by scripts/e020_rules.py


if __name__ == "__main__":
    main()
