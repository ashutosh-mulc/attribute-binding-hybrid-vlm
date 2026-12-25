"""E025: is what the inherited DeltaNet state does to the second picture one shared vector? (experiments/E025-tag-vector)

Two images, P first and Q second. `cf` = the cache after Q's block read with the states P left (normal reading).
`cc` = the same with the DeltaNet recurrent and convolution states reset at Q's block start. Both hold the same entries
for P. A "tag" is a change added to the attention keys and values of Q's tokens in `cc`, in every full-attention layer.
It is estimated once, on calibration pairs of unrelated dev scenes, as the mean of (cf - cc). Keys are averaged before
their position rotation and rotated back to each position when they are added.

Variants (recall asks about the first image, pair about the last):
  usual    cf, normal reading
  rw       cc, the reset
  patch    cc with Q's keys and values taken from cf (the known upper bound, "K" of paper_math's S battery)
  tag      cc + one vector for all of Q's image tokens, and one for each of Q's two delimiters      (primary)
  rand     cc + random directions with the norms of `tag`
  tag_pos  cc + the mean change at each token position (not one vector)
  tag_img  `tag` on the image tokens only          tag_del  on the two delimiters only
  tag_k    `tag` on the keys only                  tag_v    on the values only
  neg      cc - tag
  swap     cf - tag on Q's tokens and cf + tag on P's tokens
"""
import argparse
import collections
import copy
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
from g10 import C0, WORD, Probe, describe, encode  # noqa: E402

TAG_TEST = list(range(5500, 5800))  # rendered scenes no earlier experiment used
VARS = ("usual", "rw", "patch", "tag", "rand", "tag_pos", "tag_img", "tag_del", "tag_k", "tag_v", "neg", "swap")


def rotate_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-b, a), dim=-1)


def turn(x, cos, sin, back=False):
    """The model's position rotation of keys x (1, heads, n, d), or its inverse. cos, sin: (1, n, r), r <= d."""
    r = cos.shape[-1]
    c, s = cos[:, None].float(), sin[:, None].float()
    if back:
        s = -s
    y = x.float()
    return torch.cat([y[..., :r] * c + rotate_half(y[..., :r]) * s, y[..., r:]], dim=-1)


class Tags:
    def __init__(self, H, R, P):
        self.H, self.R, self.P = H, R, P
        self.att = [i for i, t in enumerate(H.layer_types) if t == "full_attention"]

    def rope(self, emb, pos, a, b):
        return self.H.lm.rotary_emb(emb[:, a:b], pos[:, :, a:b])

    def layout(self, encs, feats):
        H, R = self.H, self.R
        g = self.P.layout(encs[0])
        s_p, lq, s_q, e_q = g["s_p"], g["lq"], g["s_q"], g["e_q"]
        assert s_p == C0 and s_q == lq and e_q - s_q == lq - s_p, g  # same size blocks, one after the other
        for e_ in encs:
            assert torch.equal(e_["input_ids"][0][:e_q], encs[0]["input_ids"][0][:e_q])
        E = [H.embed(e_, feats) for e_ in encs]
        emb, pos = E[0]
        S0 = R.run(None, emb, pos, 0, C0)[0]
        A = R.run(copy.deepcopy(S0), emb, pos, C0, lq)[0]
        cf = R.run(copy.deepcopy(A), emb, pos, s_q, e_q)[0]
        cc = R.run(H.mix_cache(A, S0, "gdn"), emb, pos, s_q, e_q)[0]
        blk = {"p": (s_p, lq, *self.rope(emb, pos, s_p, lq)), "q": (s_q, e_q, *self.rope(emb, pos, s_q, e_q))}
        return E, A, cf, cc, blk

    def entries(self, cache, block):
        """{layer: (keys before rotation, values)} of one block, float32."""
        a, b, cos, sin = block
        return {i: (turn(cache.layers[i].keys[:, :, a:b], cos, sin, back=True),
                    cache.layers[i].values[:, :, a:b].float()) for i in self.att}

    def change(self, cf, cc, block):
        f, c = self.entries(cf, block), self.entries(cc, block)
        return {i: (f[i][0] - c[i][0], f[i][1] - c[i][1]) for i in self.att}

    def add(self, cache, delta, block, sign=1.0):
        """Copy of `cache` with sign * delta added to one block's keys and values."""
        a, b, cos, sin = block
        out = copy.deepcopy(cache)
        for i in self.att:
            for part, d in (("keys", turn(delta[i][0], cos, sin)), ("values", delta[i][1])):
                t = getattr(out.layers[i], part).clone()
                t[:, :, a:b] = (t[:, :, a:b].float() + sign * d).to(t.dtype)
                setattr(out.layers[i], part, t)
        return out

    def patch(self, base, src, block):
        a, b = block[:2]
        out = copy.deepcopy(base)
        for i in self.att:
            for part in ("keys", "values"):
                t = getattr(out.layers[i], part).clone()
                t[:, :, a:b] = getattr(src.layers[i], part)[:, :, a:b]
                setattr(out.layers[i], part, t)
        return out

    def ask(self, cache, E, e_q):
        out = []
        for emb, pos in E:
            out.append(self.R.run(copy.deepcopy(cache), emb, pos, e_q, emb.shape[1], logits=True)[1])
        return out


def shared(x):
    """(1, heads, n, d) with the image positions 1..n-2 replaced by their mean. Positions 0, n-1 are delimiters."""
    y = x.clone()
    y[:, :, 1:-1] = x[:, :, 1:-1].mean(2, keepdim=True)
    return y


def only(x, keep):
    y = torch.zeros_like(x)
    if keep == "img":
        y[:, :, 1:-1] = x[:, :, 1:-1]
    else:
        y[:, :, 0], y[:, :, -1] = x[:, :, 0], x[:, :, -1]
    return y


def random_like(tag, gen):
    """One random direction per layer, head, part and token kind (start, image, end), with the tag's norms."""
    out = {}
    for i, parts in tag.items():
        new = []
        for x in parts:
            kinds = x[:, :, [0, 1, -1]]
            g = torch.randn(kinds.shape, generator=gen).to(x.device)
            g = g / g.norm(dim=-1, keepdim=True) * kinds.norm(dim=-1, keepdim=True)
            y = g[:, :, 1:2].expand_as(x).clone()
            y[:, :, 0], y[:, :, -1] = g[:, :, 0], g[:, :, 2]
            new.append(y)
        out[i] = tuple(new)
    return out


def build(tag_pos):
    """All tag variants from the mean change at each position."""
    tag = {i: (shared(k), shared(v)) for i, (k, v) in tag_pos.items()}
    zero = torch.zeros_like
    return {"tag": tag, "tag_pos": tag_pos,
            "tag_img": {i: (only(k, "img"), only(v, "img")) for i, (k, v) in tag.items()},
            "tag_del": {i: (only(k, "del"), only(v, "del")) for i, (k, v) in tag.items()},
            "tag_k": {i: (k, zero(v)) for i, (k, v) in tag.items()},
            "tag_v": {i: (zero(k), v) for i, (k, v) in tag.items()}}


def calibrate(T, ids):
    """Mean change at each position over unrelated pairs (image A of scene k, image A of scene k+1), and per layer the
    share of the squared change on image tokens that the one shared vector accounts for."""
    H = T.H
    total, square = {}, collections.defaultdict(float)
    for k, sid in enumerate(ids):
        ims = [scenes.images(scenes.scene(s))[0] for s in (sid, ids[(k + 1) % len(ids)])]
        tf = [H.features([im])[0] for im in ims]
        _, _, cf, cc, blk = T.layout([encode(H, ims, WORD["recall"]["W1"].format(c="x"), False)], tf)
        for i, d in T.change(cf, cc, blk["q"]).items():
            if i not in total:
                total[i] = [torch.zeros_like(d[0]), torch.zeros_like(d[1])]
            for p in (0, 1):
                total[i][p] += d[p]
                square[i, p] += float((d[p][:, :, 1:-1] ** 2).sum())
    n = len(ids)
    tag_pos = {i: (t[0] / n, t[1] / n) for i, t in total.items()}
    report = {}
    for i, parts in tag_pos.items():
        for p, name in ((0, "keys"), (1, "values")):
            m = parts[p][:, :, 1:-1].mean(2)
            n_img = parts[p].shape[2] - 2
            report[f"L{i}_{name}"] = {"shared_fraction": float((m ** 2).sum()) / (square[i, p] / (n * n_img)),
                                      "tag_norm": float(m.norm()), "delim_norm": float(parts[p][:, :, [0, -1]].norm())}
    return tag_pos, report


def identities(T, encs, feats, text_E):
    """I25_zero: adding nothing is the reset. I25_true: adding the scene's own change is the patch.
    I25_unrot: un-rotated cache keys equal the model's keys before rotation. I25_plain: chunked = one forward."""
    H, R = T.H, T.R
    E, A, cf, cc, blk = T.layout(encs, feats)
    e_q = blk["q"][1]
    true = T.change(cf, cc, blk["q"])
    zero = {i: (torch.zeros_like(k), torch.zeros_like(v)) for i, (k, v) in true.items()}
    got, hooks = {}, []
    for i in T.att:
        hooks.append(H.layers[i].self_attn.k_norm.register_forward_hook(
            lambda m, a, o, i=i: got.__setitem__(i, o.detach().float().transpose(1, 2))))
    emb, pos = E[0]
    again = R.run(copy.deepcopy(A), emb, pos, blk["q"][0], e_q)[0]
    for h in hooks:
        h.remove()
    mine = T.entries(again, blk["q"])
    diff = lambda a, b: float(np.abs(np.subtract(a, b)).max())  # noqa: E731
    return {"I25_zero": diff(T.ask(T.add(cc, zero, blk["q"]), E, e_q), T.ask(cc, E, e_q)),
            "I25_true": diff(T.ask(T.add(cc, true, blk["q"]), E, e_q), T.ask(T.patch(cc, cf, blk["q"]), E, e_q)),
            "I25_unrot": max(float((mine[i][0] - got[i]).abs().max()) for i in T.att),
            "I25_plain": abs(T.ask(cf, E, e_q)[0] - H.score_feats(text_E, feats))}


def scores(T, encs, feats, tags, rand):
    E, _, cf, cc, blk = T.layout(encs, feats)
    q, p = blk["q"], blk["p"]
    caches = {"usual": cf, "rw": cc, "patch": T.patch(cc, cf, q), "rand": T.add(cc, rand, q),
              "neg": T.add(cc, tags["tag"], q, sign=-1.0),
              "swap": T.add(T.add(cf, tags["tag"], q, sign=-1.0), tags["tag"], p)}
    for name, t in tags.items():
        caches[name] = T.add(cc, t, q)
    assert set(caches) == set(VARS)
    return {name: T.ask(caches[name], E, q[1]) for name in VARS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--start", type=int, default=100, help="index into dev (2000-2149) or TAG_TEST (5500-5799)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--calib", type=int, default=100, help="dev scenes used to estimate the tag")
    ap.add_argument("--route-n", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    calib = scenes.DEV[:a.calib]
    ids = (scenes.DEV if a.split == "dev" else TAG_TEST)[a.start:a.start + a.n]
    assert len(ids) == a.n and len(calib) == a.calib, (len(ids), len(calib))
    assert not set(ids) & set(calib), "evaluation scenes overlap the calibration scenes"
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    P = Probe(H, R)
    T = Tags(H, R, P)

    def sha(p):
        return hashlib.sha256(open(os.path.join(HERE, p), "rb").read()).hexdigest()
    res = {"model": a.model, "dtype": a.dtype, "device": a.device, "split": a.split, "scene_ids": ids,
           "calib_ids": calib, "layers": T.att, "env": hz.env_info(__file__),
           "sha256": {f: sha(f) for f in ("g25.py", "g10.py", "g5.py", "harness.py", "scenes.py")}}
    t0 = time.time()
    tag_pos, res["tag_report"] = calibrate(T, calib)
    tags = build(tag_pos)
    print(f"calibrated on {len(calib)} pairs, {time.time() - t0:.0f}s", flush=True)
    S = collections.defaultdict(list)
    ident = collections.defaultdict(float)
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
        tf = [H.features([im])[0] for im in ims]
        rand = random_like(tags["tag"], torch.Generator().manual_seed(int(sid)))
        if k < a.route_n:
            encs = [encode(H, [ims[0], ims[1]], WORD["recall"]["W1"].format(c=c), False) for c in caps]
            for key, v in identities(T, encs, [tf[0], tf[1]], encs[0]).items():
                ident[key] = max(ident[key], v)
            print("identities", {k_: round(v_, 8) for k_, v_ in ident.items()}, flush=True)
        m = collections.defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])
        for x in (0, 1):
            for arm, order in (("recall", (x, 1 - x)), ("pair", (1 - x, x))):
                texts = [WORD[arm]["W1"].format(c=c) for c in (caps[x], caps[1 - x])]
                encs = [encode(H, [ims[order[0]], ims[order[1]]], t, False) for t in texts]
                for var, sc_ in scores(T, encs, [tf[order[0]], tf[order[1]]], tags, rand).items():
                    m[f"{arm}|{var}"][x][x], m[f"{arm}|{var}"][x][1 - x] = sc_
        for key, v in m.items():
            S[key].append(v)
        if k < 3 or k % 10 == 9:
            print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["timing_s"] = time.time() - t0
    res["identity"] = dict(ident)
    res["finite"] = bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values()))
    res["scores"] = {k: np.asarray(v, float).tolist() for k, v in S.items()}
    res["describe"] = {k: describe(v) for k, v in S.items()}
    json.dump(res, open(os.path.join(a.out, "g25_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("identity", res["identity"], "finite", res["finite"])
    print("done", a.out, flush=True)  # rules are computed by scripts/e025_rules.py


if __name__ == "__main__":
    main()
