from __future__ import annotations

import os
from collections import defaultdict

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from .cache import resolve
from .data import Item
from .gdn import Plan, install, use_plan


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class Runner:
    def __init__(self, name: str, batch_size: int = 16, dtype=None):
        self.dev, self.bs = device(), batch_size
        dtype = dtype or (torch.bfloat16 if self.dev == "cuda" else torch.float32)
        name = resolve(name)
        self.proc = AutoProcessor.from_pretrained(name)
        self.tok = self.proc.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype, attn_implementation="sdpa").to(self.dev).eval()
        self.recurrent = install(self.model)
        self.image_token = self.model.config.image_token_id
        self._pix = {}                                       # image -> patches; every image is asked about many times
        self.start, self.end = (self.tok.convert_tokens_to_ids(t) for t in ("<|vision_start|>", "<|vision_end|>"))

    def patches(self, im):
        if id(im) not in self._pix:
            enc = self.proc.image_processor(images=[im], size=dict(shortest_edge=1024, longest_edge=16777216), return_tensors="pt")
            self._pix[id(im)] = (enc["pixel_values"].to(self.model.dtype), enc["image_grid_thw"], im)     # keeping im keeps its id unique
        return self._pix[id(im)]

    # ---- prompts -------------------------------------------------------------------------------
    def _encode_passages(self, it: Item) -> dict:
        """Passages are cut to the same number of tokens, so that positions and states can be exchanged exactly."""
        hole = "@@BODY@@"
        text = self.proc.apply_chat_template([dict(role="user", content=[dict(type="text", text=hole)])], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pre, post = text.split(hole)
        ids_of = lambda t: self.tok(t, add_special_tokens=False).input_ids
        ids, gap = ids_of(pre), ids_of("\n\n")
        bounds = [0, len(ids)]
        for i, p in enumerate(it.segments):
            body = ids_of(p)[: it.cut]
            assert len(body) == it.cut, "passage shorter than the cut"
            ids += (ids_of(f"Passage {i + 1}: ") if it.meta.get("labelled") else []) + body + gap
            bounds.append(len(ids))
        a, b = (ids_of(x) for x in it.answers)
        assert a[0] != b[0]
        ids += ids_of(it.question + post)
        return dict(item=it, ids=torch.tensor(ids), cand=(a[0], b[0]), bounds=[*bounds, len(ids)])

    def encode(self, it: Item) -> dict:
        if it.cut:
            return self._encode_passages(it)
        body = "".join(it.segments) + it.question
        content = []
        for i in range(len(it.images)):
            content += ([dict(type="text", text=f"Image {i + 1}:")] if it.meta.get("labelled") else []) + [dict(type="image")]
        content.append(dict(type="text", text=body))
        text = self.proc.apply_chat_template([dict(role="user", content=content)], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        # Score at the first token where the two answers differ; a shared beginning is given to the model.
        a, b = (self.tok(x, add_special_tokens=False).input_ids for x in it.answers)
        n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        assert n is not None, f"answers not separable by tokens: {it.answers}"
        pad = self.tok.convert_ids_to_tokens(self.image_token)
        for im in it.images:                                 # one placeholder per image token, as the processor does it
            text = text.replace(pad, "<|room|>" * (self.patches(im)[1].prod().item() // self.proc.image_processor.merge_size ** 2), 1)
        text = text.replace("<|room|>", pad)
        ids = torch.tensor(self.tok(text, add_special_tokens=False).input_ids + a[:n])
        rec = dict(item=it, ids=ids, cand=(a[n], b[n]))
        if it.images:
            s, e = ((ids == t).nonzero().flatten().tolist() for t in (self.start, self.end))
            assert len(s) == len(it.images)
            if it.meta.get("labelled"):                      # a written label belongs to the input it names
                for i, x in enumerate(s):
                    lab = self.tok(f"Image {i + 1}:", add_special_tokens=False).input_ids
                    assert ids[x - len(lab) : x].tolist() == lab
                    s[i] = x - len(lab)
            rec["bounds"] = [0, *s, e[-1] + 1, len(ids)]
        else:
            off = self.tok(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
            c0 = text.index(it.segments[0]); c1 = c0 + len(it.segments[0]); c2 = c1 + len(it.segments[1])
            at = lambda c: next(i for i, (x, y) in enumerate(off) if y > c)
            rec["bounds"] = [0, at(c0), at(c1), at(c2), len(ids)]
        return rec

    def batches(self, items: list[Item]):
        """Rows in one batch share segment edges, so one plan fits all of them; only the tail is padded."""
        groups = defaultdict(list)
        for it in items:
            r = self.encode(it)
            groups[tuple(r["bounds"][:-1])].append(r)
        for g in groups.values():
            g.sort(key=lambda r: len(r["ids"]))
            for i in range(0, len(g), self.bs):
                yield g[i : i + self.bs]

    def collate(self, recs):
        L = max(len(r["ids"]) for r in recs)
        pad = self.tok.pad_token_id
        ids = torch.full((len(recs), L), pad); mask = torch.zeros(len(recs), L, dtype=torch.long)
        for i, r in enumerate(recs):
            n = len(r["ids"]); ids[i, :n] = r["ids"]; mask[i, :n] = 1
        out = dict(input_ids=ids, attention_mask=mask)
        ims = [self.patches(im) for r in recs for im in r["item"].images]
        if ims:
            out.update(mm_token_type_ids=((ids == self.image_token) & (mask == 1)).long(), pixel_values=torch.cat([x[0] for x in ims]), image_grid_thw=torch.cat([x[1] for x in ims]))
        return {k: v.to(self.dev) for k, v in out.items()}, [*recs[0]["bounds"][:-1], L]

    # ---- forward -------------------------------------------------------------------------------
    @torch.inference_mode()
    def prepare(self, batch):
        """Run the vision tower and position logic once, so that every condition reuses them."""
        core = self.model.model
        if "image_grid_thw" in batch:
            pos, _ = core.get_rope_index(batch["input_ids"], image_grid_thw=batch["image_grid_thw"], attention_mask=batch["attention_mask"], mm_token_type_ids=batch["mm_token_type_ids"])
        else:
            pos = (batch["attention_mask"].cumsum(-1) - 1).clamp_min(0)[None].expand(3, -1, -1).clone()
        out = dict(batch, position_ids=pos)
        if self.recurrent and "pixel_values" in batch:      # Qwen3-VL also feeds vision features to later layers
            emb = core.get_input_embeddings()(batch["input_ids"])
            feats = torch.cat(core.get_image_features(batch["pixel_values"], batch["image_grid_thw"], return_dict=True).pooler_output).to(emb)
            where = batch["input_ids"] == self.image_token
            emb[where] = feats
            out["inputs_embeds"] = emb
        return out

    @torch.inference_mode()
    def forward(self, prep, plan: Plan | None = None, swap=None, cut=None, flip=None):
        """swap = (block1, block2): exchange the rotary positions of two equal blocks, block = (start, end).
        cut  = list of (earlier, later) blocks: later cannot attend to earlier in the full-attention layers.
        flip = (block1, block2): block 1 attends to block 2 instead of the reverse."""
        pos, mask = prep["position_ids"], prep["attention_mask"]
        if swap:
            (s1, e1), (s2, e2) = swap
            assert e1 - s1 == e2 - s2, "position swap needs blocks of equal length"
            pos = pos.clone()
            pos[..., s1:e1], pos[..., s2:e2] = prep["position_ids"][..., s2:e2], prep["position_ids"][..., s1:e1]
        if cut or flip:
            m = mask.bool(); L = m.shape[1]
            full = (torch.ones(L, L, dtype=torch.bool, device=self.dev).tril()[None, None] & m[:, None, None, :]).clone()
            pairs = [] if not cut else [cut] if isinstance(cut[0][0], int) else cut
            for (s1, e1), (s2, e2) in [*pairs, *([flip] if flip else [])]:
                full[:, :, s2:e2, s1:e1] = False
            if flip:
                (s1, e1), (s2, e2) = flip
                full[:, :, s1:e1, s2:e2] = True
            full |= torch.eye(L, dtype=torch.bool, device=self.dev)      # padded rows must see something
            mask = dict(full_attention=full, linear_attention=mask) if self.recurrent else full     # Qwen3-VL has one kind of layer
        if "inputs_embeds" in prep:
            kw = dict(inputs_embeds=prep["inputs_embeds"])
        else:
            kw = {k: v for k, v in prep.items() if k in ("input_ids", "pixel_values", "image_grid_thw", "mm_token_type_ids")}
        n = prep["attention_mask"].sum(1) - 1
        with use_plan(plan):
            h = self.model.model(**kw, position_ids=pos, attention_mask=mask, use_cache=False).last_hidden_state
        return self.model.lm_head(h[torch.arange(len(n)), n]).float()

    def margins(self, recs, logits):
        lp = logits.log_softmax(-1)
        return [(lp[i, r["cand"][0]] - lp[i, r["cand"][1]]).item() for i, r in enumerate(recs)]


def fetch(models, dest=None):
    from huggingface_hub import snapshot_download
    for m in models:
        print(m, "->", snapshot_download(m, local_dir=os.path.join(dest, m.split("/")[-1]) if dest else None, ignore_patterns=["*.gguf", "original/*"]))
