"""E021: what carries the order signal, and what must the inherited state have read?
(experiments/E021-state-content/README.md)

A prompt is [chat prefix][block P][block Q][question]. An image block is <|vision_start|> tokens <|vision_end|>; a text
block is <passage> ... </passage>. At the start of Q's block the DeltaNet states are edited. The attention cache is never
touched. Each DeltaNet layer keeps two states: the recurrent matrices ("rec") and a short convolution buffer ("conv").
Conditions, image blocks:
  usual     the state P left
  rw        rec and conv <- the state after the chat prefix (the rewind of E012)
  rw_rec    rec only <- prefix state; conv kept
  rw_conv   conv only <- prefix state; rec kept
  sw_image  both <- the state after the chat prefix + another image block
  sw_blank  both <- ... + a blank 256-px image block
  sw_text   both <- ... + neutral prose with as many tokens as P's block
  sw_delim  both <- ... + <|vision_start|><|vision_end|> alone
  sw_naked  both <- ... + the other image's tokens without its delimiters
  wide      state as usual; positions from Q's block on shifted as if P's block had one position per token
  rw_wide   rw with the same shift
Conditions, text blocks: usual, rw, rw_rec, rw_conv, sw_passage (another passage), sw_image (another image).
Quadruple rows = the image (passage) asked about, columns = the item's two questions or captions, correct on the
diagonal. "first" asks about P, "last" about Q. Both orders of the two images (passages) are run.
Identities (first --route-n items): I21_noop (own state written back), I21_parts (rw_rec then rw_conv equals rw) and
I21_shift0 (zero position shift) use the same route; I21_plain (against one plain forward) a different one (D17).
"""
import argparse
import collections
import copy
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import harness as hz  # noqa: E402
import scenes  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import C0, Probe, describe, encode  # noqa: E402
from g11 import img_state  # noqa: E402
from g20 import load_nb, png  # noqa: E402

FRESH = list(range(4300, 4600))  # twin seeds never used before (E020 takes 4000-4299)
IMG_CONDS = ["usual", "rw", "rw_rec", "rw_conv", "sw_image", "sw_blank", "sw_text", "sw_delim", "sw_naked", "wide",
             "rw_wide"]
TXT_CONDS = ["usual", "rw", "rw_rec", "rw_conv", "sw_passage", "sw_image"]
WORDS = ("first", "last")
ASK = {"twins": 'Does the {o} image show "{c}"? Please answer yes or no.',
       "nb": "Answer about the {o} image only. {c} Please answer yes or no.",
       "text": 'Does the {o} passage mention "{c}"? Please answer yes or no.'}
BLOCK = {"short": "<passage>\nThere is {c}.\n</passage>\n",
         "long": "<passage>\nThis picture was taken indoors against a plain light background. It shows {c}. The lighting "
                 "is even, and there is no writing anywhere in the frame.\n</passage>\n"}
NEUTRAL = (" The committee met on Tuesday to review the schedule for the coming months. Members discussed the budget, "
           "the timeline and several small changes to the plan. They agreed to gather again after the holidays and to "
           "settle the remaining details then. A summary of the meeting will be sent to everyone who attended, together "
           "with a list of open questions and the people who offered to look into them.")


def mix_part(H, base, src, part):
    """Copy of `base` whose DeltaNet "rec", "conv" or "all" states are taken from `src`, in every DeltaNet layer."""
    names = {"rec": ("recurrent_states",), "conv": ("conv_states",), "all": ("recurrent_states", "conv_states")}[part]
    out = copy.deepcopy(base)
    for i, t in enumerate(H.layer_types):
        if t != "linear_attention":
            continue
        for name in names:
            for k, v in getattr(src.layers[i], name).items():
                assert v is not None, (i, name, k)
                getattr(out.layers[i], name)[k] = v.clone()
    return out


def token_ids(H, s):
    return H.proc.tokenizer.encode(s, add_special_tokens=False)


def emb_pos(H, ids):
    """Embeddings and positions of a text-only token list (all three position components equal)."""
    x = torch.tensor([ids], device=H.device)
    pos = torch.arange(len(ids), device=H.device)[None, None].expand(3, 1, -1)
    return H.model.get_input_embeddings()(x), pos


def state_of(R, emb, pos):
    return R.run(None, emb, pos, 0, emb.shape[1])[0]


def shifted(E, s, d):
    """E with every position from token s on moved up by d."""
    out = []
    for emb, pos in E:
        p = pos.clone()
        p[:, :, s:] += d
        out.append((emb, p))
    return out


class Donors:
    """Source states that do not depend on the item: blank image, bare delimiters, neutral prose."""

    def __init__(self, H, R, P):
        self.H, self.R, self.P = H, R, P
        blank = scenes.blank(256)
        self.blank = img_state(P, blank, H.features([blank])[0])
        self.prefix_ids = None
        self.neutral = token_ids(H, NEUTRAL * 8)

    def set_prefix(self, ids):
        assert len(ids) == C0, ids
        if self.prefix_ids is None:
            self.prefix_ids = ids
            d = [self.H.cfg.vision_start_token_id, self.H.vision_end_id]
            self.delim = state_of(self.R, *emb_pos(self.H, ids + d))
        assert ids == self.prefix_ids

    def text(self, n):
        assert n <= len(self.neutral), (n, len(self.neutral))
        return state_of(self.R, *emb_pos(self.H, self.prefix_ids + self.neutral[:n]))

    def naked(self, img, feat):
        H = self.H
        enc = encode(H, [img], 'Does the input show "x"? Please answer yes or no.', False)
        (ps, pe), = H.image_spans(enc)
        emb, pos = H.embed(enc, [feat])
        keep = list(range(C0)) + list(range(ps, pe))
        return state_of(self.R, emb[:, keep], pos[:, :, keep])


def items_of(kind, split, start, n, root):
    """[(id, getter of the two images or None, the two questions or captions)]."""
    if kind == "nb":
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


def empty_quad():
    return [[np.nan, np.nan], [np.nan, np.nan]]


def image_item(H, R, P, D, ims, fs, other, ofeat, ask, qs, route):
    m = collections.defaultdict(empty_quad)
    ident = {}
    S_img = img_state(P, other, ofeat)
    S_naked = D.naked(other, ofeat)
    for r in (0, 1):
        p, q = r, 1 - r
        encs = [encode(H, [ims[p], ims[q]], ask.format(o=w, c=qs[j]), False) for w in WORDS for j in (0, 1)]
        (ps, pe), (vs, ve) = H.image_spans(encs[0])
        lq, s_q, e_q = pe + 1, vs - 1, ve + 1
        assert ps - 1 == C0 and s_q == lq
        for e_ in encs:
            assert torch.equal(e_["input_ids"][0][:e_q], encs[0]["input_ids"][0][:e_q])
        D.set_prefix(encs[0]["input_ids"][0][:C0].tolist())
        E = [H.embed(e_, [fs[p], fs[q]]) for e_ in encs]
        emb, pos = E[0]
        S0 = R.run(None, emb, pos, 0, C0)[0]
        A = R.run(None, emb, pos, 0, lq)[0]
        # positions P's block would have taken with one position per token, minus what M-RoPE gave it
        delta = (lq - C0) - int(pos[0, 0, s_q] - pos[0, 0, C0])
        assert delta >= 0
        E_wide = shifted(E, s_q, delta)
        rw = mix_part(H, A, S0, "all")
        make = {"usual": lambda: A, "rw": lambda: rw, "rw_rec": lambda: mix_part(H, A, S0, "rec"),
                "rw_conv": lambda: mix_part(H, A, S0, "conv"), "sw_image": lambda: mix_part(H, A, S_img, "all"),
                "sw_blank": lambda: mix_part(H, A, D.blank, "all"),
                "sw_text": lambda: mix_part(H, A, D.text(lq - C0), "all"),
                "sw_delim": lambda: mix_part(H, A, D.delim, "all"), "sw_naked": lambda: mix_part(H, A, S_naked, "all"),
                "wide": lambda: A, "rw_wide": lambda: rw}
        for c in IMG_CONDS:
            sc = P.cont(make[c](), E_wide if c.endswith("wide") else E, s_q, e_q)
            for j in (0, 1):
                m[f"first|{c}"][p][j] = sc[j]
                m[f"last|{c}"][q][j] = sc[2 + j]
            if route and c == "usual":
                usual = sc
        if route:
            v = P.cont(mix_part(H, A, A, "all"), E, s_q, e_q)
            ident["I21_noop"] = max(ident.get("I21_noop", 0.0), max(abs(a - b) for a, b in zip(v, usual)))
            v = P.cont(mix_part(H, mix_part(H, A, S0, "rec"), S0, "conv"), E, s_q, e_q)
            w = P.cont(rw, E, s_q, e_q)
            ident["I21_parts"] = max(ident.get("I21_parts", 0.0), max(abs(a - b) for a, b in zip(v, w)))
            v = P.cont(A, shifted(E, s_q, 0), s_q, e_q)
            ident["I21_shift0"] = max(ident.get("I21_shift0", 0.0), max(abs(a - b) for a, b in zip(v, usual)))
            plain = H.score_feats(encs[0], [fs[p], fs[q]])
            ident["I21_plain"] = max(ident.get("I21_plain", 0.0), abs(plain - usual[0]))
    return m, ident, delta


def text_item(H, R, P, D, caps, other_cap, other, ofeat, pre, post, route):
    m = collections.defaultdict(empty_quad)
    ident = {}
    S_img = img_state(P, other, ofeat)
    D.set_prefix(pre)
    for fmt, block in BLOCK.items():
        S_pas = state_of(R, *emb_pos(H, pre + token_ids(H, block.format(c=other_cap))))
        for r in (0, 1):
            p, q = r, 1 - r
            bp, bq = token_ids(H, block.format(c=caps[p])), token_ids(H, block.format(c=caps[q]))
            tails = [token_ids(H, ASK["text"].format(o=w, c=caps[j]) + post) for w in WORDS for j in (0, 1)]
            E = [emb_pos(H, pre + bp + bq + t) for t in tails]
            s_q = len(pre) + len(bp)
            e_q = s_q + len(bq)
            S0 = R.run(None, *E[0], 0, C0)[0]
            A = R.run(None, *E[0], 0, s_q)[0]
            rw = mix_part(H, A, S0, "all")
            make = {"usual": lambda: A, "rw": lambda: rw, "rw_rec": lambda: mix_part(H, A, S0, "rec"),
                    "rw_conv": lambda: mix_part(H, A, S0, "conv"), "sw_passage": lambda: mix_part(H, A, S_pas, "all"),
                    "sw_image": lambda: mix_part(H, A, S_img, "all")}
            for c in TXT_CONDS:
                sc = P.cont(make[c](), E, s_q, e_q)
                for j in (0, 1):
                    m[f"{fmt}|first|{c}"][p][j] = sc[j]
                    m[f"{fmt}|last|{c}"][q][j] = sc[2 + j]
                if route and c == "usual":
                    usual = sc
            if route:
                v = P.cont(mix_part(H, A, A, "all"), E, s_q, e_q)
                ident["I21_noop"] = max(ident.get("I21_noop", 0.0), max(abs(a - b) for a, b in zip(v, usual)))
                v = P.cont(mix_part(H, mix_part(H, A, S0, "rec"), S0, "conv"), E, s_q, e_q)
                w = P.cont(rw, E, s_q, e_q)
                ident["I21_parts"] = max(ident.get("I21_parts", 0.0), max(abs(a - b) for a, b in zip(v, w)))
                emb, pos = E[0]
                plain = H._yn(H.model(inputs_embeds=emb, position_ids=pos, logits_to_keep=1, use_cache=False).logits)
                ident["I21_plain"] = max(ident.get("I21_plain", 0.0), abs(plain - usual[0]))
    return m, ident


@torch.no_grad()
def run_job(H, R, job, root, out_dir, route_n):
    kind, model, dtype, split, start, n = job
    print("JOB", job, flush=True)
    P = Probe(H, R)
    D = Donors(H, R, P)
    items = items_of(kind, split, start, n, root)
    if kind == "text":
        full = H.prompt(0, "SENTINEL")
        pre, post = token_ids(H, full[:full.index("SENTINEL")]), full[full.index("SENTINEL") + len("SENTINEL"):]
        assert len(pre) == C0, pre
    S = collections.defaultdict(list)
    ident = collections.defaultdict(float)
    deltas = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    first = None
    nxt = None
    for i, (iid, get, qs) in enumerate(items):
        ims = nxt if nxt is not None else get()
        if first is None:
            first = (ims, qs)
        if i + 1 < len(items):
            nxt = items[i + 1][1]()
            other, other_cap = nxt[0], items[i + 1][2][0]
        else:
            other, other_cap = first[0][0], first[1][0]
        ofeat = H.features([other])[0]
        if kind == "text":
            m, idn = text_item(H, R, P, D, qs, other_cap, other, ofeat, pre, post, i < route_n)
        else:
            fs = [H.features([im])[0] for im in ims]
            m, idn, delta = image_item(H, R, P, D, ims, fs, other, ofeat, ASK[kind], qs, i < route_n)
            deltas.append(delta)
        for k, v in m.items():
            S[k].append(v)
        for k, v in idn.items():
            ident[k] = max(ident[k], float(v))
        if i == 0:
            print("identities", dict(ident), "peak GB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True)
        if i < 3 or i % 10 == 9:
            print(f"item {i + 1}/{n}  {time.time() - t0:.0f}s", flush=True)

    def sha(p):
        return hashlib.sha256(open(os.path.join(HERE, p), "rb").read()).hexdigest()
    res = {"kind": kind, "model": model, "dtype": dtype, "split": split, "start": start, "n": n,
           "ids": [int(it[0]) for it in items], "conds": TXT_CONDS if kind == "text" else IMG_CONDS, "ask": ASK[kind],
           "blocks": BLOCK if kind == "text" else None, "env": hz.env_info(__file__),
           "sha256": {f: sha(f) for f in ("g21.py", "g20.py", "g11.py", "g10.py", "g5.py", "harness.py", "scenes.py")},
           "identity": dict(ident), "position_shift": deltas, "s_per_item": (time.time() - t0) / n,
           "finite": bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values())),
           "scores": {k: np.asarray(v, float).tolist() for k, v in S.items()},
           "describe": {k: describe(v) for k, v in S.items()}}
    name = f"g21_{kind}_{model.split('/')[-1]}_{split}.json"
    json.dump(res, open(os.path.join(out_dir, name), "w"), indent=1, default=hz.jsonable)
    print("saved", name, "identity", res["identity"], "finite", res["finite"], "s/item", round(res["s_per_item"], 1),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="kind:model:dtype:split:start:n, comma separated; kind twins|nb|text")
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--route-n", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [j.split(":") for j in a.jobs.split(",")]
    H = R = None
    loaded = None
    for kind, model, dtype, split, start, n in jobs:  # list jobs of one model together: it is loaded once
        if loaded != (model, dtype):
            H = R = None
            gc.collect()
            torch.cuda.empty_cache()
            H = hz.Harness(model, dtype, "cuda")
            R = Runner(H)
            loaded = (model, dtype)
        run_job(H, R, (kind, model, dtype, split, int(start), int(n)), a.data, a.out, a.route_n)
    print("done", a.out, flush=True)  # gate and rules are computed locally by scripts/e021_rules.py


if __name__ == "__main__":
    main()
