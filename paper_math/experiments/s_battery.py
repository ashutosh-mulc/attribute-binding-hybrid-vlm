"""S battery (math paper): replication on fresh scenes, where the order signal sits in attention memory, and the repair
against controls. Pre-registration: README.md, section "S battery" (written before any S run). Rules: s_rules.py.

Layout and arms as R (r_battery.py): block P then block Q; recall asks about the first image, pair about the last,
harm shows an unrelated scene O and then the target (pair wording). S0 = states after the 3-token chat prefix.

--mode factorial  all 16 sets of open channels {y, a, z, p}, recall and pair, W1. Cell c_yazp, 1 = open.
--mode localise   the attention key/value entries of Q's tokens are taken from the usual or the rewound pass:
    usual, rw; into rw, from usual: K (keys and values, all layers), Kk (keys), Kv (values), L<l> (layer l only),
    N<l> (all layers but l), Kd (the two vision delimiters only), Ki (the image tokens only);
    into usual, from rw: S (keys and values: only the states are usual), uKk (keys), uKv (values).
    Everything not named (question state: matrices and conv buffers) stays that of the pass written into.
--mode natural    the localise cells of NAT on NaturalBench yes/no test items (real photos; loader and prompts of g16.py).
--mode repair     frozen edits of the state the second image inherits (r_repair.py's theta; s_theta.json holds the fitted
    and the LP edit of R5) against controls: uni25/50/75 (theta constant), unim (constant, the fit's mean), lmean (the
    fit's layer means), permA/B/C (the fit's head values shuffled within each layer). Arms harm, sep (= recall), pair,
    alone, wordings W1 and W3.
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
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
sys.path.insert(0, os.path.join(ROOT, "code"))
import harness as hz  # noqa: E402
import scenes  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import C0, WORD, Probe, describe, encode  # noqa: E402

W3 = {"recall": 'Look at the image that comes first. Does it show "{c}"? Please answer yes or no.',
      "pair": 'Look at the image that comes last. Does it show "{c}"? Please answer yes or no.'}  # as r_battery.py
CELLS16 = [f"c_{y}{a}{z}{p}" for y in (0, 1) for a in (0, 1) for z in (0, 1) for p in (0, 1)]
BASIC = ["usual", "rw", "K", "Kk", "Kv", "S", "uKk", "uKv"]
NAT = BASIC + ["Kd", "Ki"]
REPAIR = ["usual", "rw", "fit", "lp25", "lp50", "uni25", "uni50", "uni75", "unim", "lmean", "permA", "permB", "permC"]


class Loc:
    def __init__(self, H, R, P):
        self.H, self.R, self.P = H, R, P
        self.att = [i for i, t in enumerate(H.layer_types) if t == "full_attention"]
        self.ident = collections.defaultdict(float)

    def note(self, k, v):
        self.ident[k] = max(self.ident[k], float(v))

    def ask(self, base, E, e_q):
        out = []
        for j, (emb, pos) in enumerate(E):
            c = copy.deepcopy(base) if j < len(E) - 1 else base
            out.append(self.R.run(c, emb, pos, e_q, emb.shape[1], logits=True)[1])
        return out

    def kv(self, base, src, toks, layers=None, parts=("keys", "values")):
        """Copy of `base` with the named parts of the attention entries of tokens `toks` taken from `src`."""
        out = copy.deepcopy(base)
        idx = torch.as_tensor(list(toks), device=self.H.device)
        for i in self.att if layers is None else layers:
            for part in parts:
                t = getattr(out.layers[i], part).clone()
                t[:, :, idx] = getattr(src.layers[i], part)[:, :, idx]
                setattr(out.layers[i], part, t)
        return out

    def layout(self, encs, feats):
        g = self.P.layout(encs[0])
        s_p, lq, s_q, e_q = g["s_p"], g["lq"], g["s_q"], g["e_q"]
        assert s_p == C0 and s_q == lq, g
        for e_ in encs:
            assert torch.equal(e_["input_ids"][0][:e_q], encs[0]["input_ids"][0][:e_q])
        E = [self.H.embed(e_, feats) for e_ in encs]
        S0 = self.R.run(None, *E[0], 0, C0)[0]
        A = self.R.run(copy.deepcopy(S0), *E[0], C0, lq)[0]
        return E, S0, A, s_p, s_q, e_q

    def factorial(self, encs, feats):
        H, R = self.H, self.R
        E, S0, A, s_p, s_q, e_q = self.layout(encs, feats)
        emb, pos = E[0]
        nq = e_q - s_q
        assert nq == s_q - s_p
        mask = R.mask(s_q, nq, rows=list(range(nq)), cols=(s_p, s_q))
        ptie = pos.clone()
        ptie[:, :, s_q:e_q] = pos[:, :, s_p:s_q]
        out = {}
        for y in (0, 1):
            for a in (0, 1):
                for p in (0, 1):
                    start = copy.deepcopy(A) if y else H.mix_cache(A, S0, "gdn")
                    c = R.run(start, emb, pos if p else ptie, s_q, e_q, mask=None if a else mask)[0]
                    out[f"c_{y}{a}1{p}"] = self.ask(copy.deepcopy(c), E, e_q)
                    out[f"c_{y}{a}0{p}"] = self.ask(H.mix_cache(c, S0, "gdn"), E, e_q)
        return out

    def cells(self, encs, feats, names, check=False):
        H, R = self.H, self.R
        E, S0, A, s_p, s_q, e_q = self.layout(encs, feats)
        emb, pos = E[0]
        cf = R.run(copy.deepcopy(A), emb, pos, s_q, e_q)[0]
        cc = R.run(H.mix_cache(A, S0, "gdn"), emb, pos, s_q, e_q)[0]
        q = range(s_q, e_q)
        for i in self.att:
            assert cf.layers[i].keys.shape[2] == e_q, (cf.layers[i].keys.shape, e_q)
        if check:
            for i in self.att:  # the first block's entries are the same tensors' values in both passes
                for part in ("keys", "values"):
                    d = getattr(cf.layers[i], part)[:, :, :s_q] - getattr(cc.layers[i], part)[:, :, :s_q]
                    self.note("I_first_block", d.abs().max())
        out = {}
        for n in names:
            if n == "usual":
                c = copy.deepcopy(cf)
            elif n == "rw":
                c = copy.deepcopy(cc)
            elif n == "K":
                c = self.kv(cc, cf, q)
            elif n == "Kk":
                c = self.kv(cc, cf, q, parts=("keys",))
            elif n == "Kv":
                c = self.kv(cc, cf, q, parts=("values",))
            elif n == "S":
                c = self.kv(cf, cc, q)
            elif n == "uKk":
                c = self.kv(cf, cc, q, parts=("keys",))
            elif n == "uKv":
                c = self.kv(cf, cc, q, parts=("values",))
            elif n == "Kd":
                c = self.kv(cc, cf, [s_q, e_q - 1])
            elif n == "Ki":
                c = self.kv(cc, cf, range(s_q + 1, e_q - 1))
            elif n[0] == "L":
                c = self.kv(cc, cf, q, layers=[int(n[1:])])
            elif n[0] == "N":
                c = self.kv(cc, cf, q, layers=[i for i in self.att if i != int(n[1:])])
            else:
                raise ValueError(n)
            out[n] = self.ask(c, E, e_q)
        if check:  # both parts of Q's entries and the states from the usual pass = the usual pass, and the reverse
            u = self.ask(H.mix_cache(self.kv(cc, cf, q), cf, "gdn"), E, e_q)
            r = self.ask(H.mix_cache(self.kv(cf, cc, q), cc, "gdn"), E, e_q)
            two = self.ask(self.kv(self.kv(cc, cf, q, parts=("keys",)), cf, q, parts=("values",)), E, e_q)
            self.note("I_all_usual", np.abs(np.subtract(u, out["usual"])).max())
            self.note("I_all_rw", np.abs(np.subtract(r, out["rw"])).max())
            self.note("I_two_steps", np.abs(np.subtract(two, out["K"])).max())
        return out


def make_thetas(path, shape, device):
    d = json.load(open(path))
    fit, lp = np.asarray(d["fit"], np.float32), np.asarray(d["lp"], np.float32).reshape(shape)
    assert fit.shape == tuple(shape), (fit.shape, shape)
    th = {"usual": np.zeros(shape), "rw": np.ones(shape), "fit": fit, "lp25": 0.25 * lp, "lp50": 0.5 * lp}
    th.update({f"uni{int(100 * u)}": np.full(shape, u) for u in (0.25, 0.5, 0.75)})
    th["unim"] = np.full(shape, fit.mean())
    th["lmean"] = np.concatenate([np.repeat(fit[:, :-1].mean(1, keepdims=True), shape[1] - 1, 1), fit[:, -1:]], 1)
    for k, nm in enumerate(("permA", "permB", "permC")):
        rng, x = np.random.RandomState(11 + k), fit.copy()
        for r in x:
            r[:-1] = r[:-1][rng.permutation(shape[1] - 1)]
        th[nm] = x
    assert set(th) == set(REPAIR)
    return {k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device) for k, v in th.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("factorial", "localise", "natural", "repair"))
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="test", choices=("dev", "test"))
    ap.add_argument("--seed0", type=int, default=3700)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--data", default="/kaggle/input")
    ap.add_argument("--smoke", action="store_true", help="identities, timing and finiteness only; no score printed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fp32 = a.dtype == "float32"
    if a.mode == "repair":
        import r_repair as rr  # wraps the kernel so that an edited state is never overwritten in place
        assert "0.8B" in a.model and fp32, "the edit was fitted on 0.8B float32"
    H = hz.Harness(a.model, a.dtype, a.device)
    H.model.requires_grad_(False)
    R = Runner(H)
    P = Probe(H, R)
    B = Loc(H, R, P)
    S = collections.defaultdict(list)
    t0 = time.time()
    if a.mode == "natural":
        import g16
        items = g16.load(a.data, a.split)[:a.n]
        ids = [it["index"] for it in items]
    else:
        pool = scenes.DEV if a.split == "dev" else scenes.TEST
        ids = [s for s in pool if s >= a.seed0][:a.n]
    assert len(ids) == a.n, (len(ids), a.n)
    names = {"factorial": CELLS16, "natural": NAT, "repair": REPAIR,
             "localise": NAT + [f"L{i}" for i in B.att] + [f"N{i}" for i in B.att]}[a.mode]
    if a.mode == "repair":
        ed = rr.Edit(H, R, P)
        im0 = scenes.images(scenes.scene(ids[0]))[0]
        e0 = encode(H, [im0], WORD["pair"]["W1"].format(c="x"), False)
        st0 = R.run(None, *H.embed(e0, [H.features([im0])[0]]), 0, C0)[0]
        shape = (len(ed.lin), rr.get_gdn(st0, ed.lin[0])[0].shape[1] + 1)
        th = make_thetas(os.path.join(HERE, "s_theta.json"), shape, H.device)

    def sha(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    files = ("s_battery.py", "s_rules.py", "r_repair.py", "s_theta.json", "README.md")
    res = {"mode": a.mode, "model": a.model, "dtype": a.dtype, "split": a.split, "ids": ids, "names": names,
           "attention_layers": B.att, "env": hz.env_info(os.path.join(ROOT, "code", "qwen", "g10.py")),
           "sha256": {f: sha(os.path.join(HERE, f)) for f in files}}
    lim = {"I_first_block": 0.0, "I_all_usual": 1e-4 if fp32 else 1e-3, "I_all_rw": 1e-4 if fp32 else 1e-3,
           "I_two_steps": 1e-4 if fp32 else 1e-3, "I_path": 1e-3}

    def item(k):
        """{arm: ([(images, feats) per x], template)}, captions per x, alone inputs."""
        if a.mode == "natural":
            it = items[k]
            ims, qs = [g16.image(it["image_0"]), g16.image(it["image_1"])], [it["question_0"], it["question_1"]]
            other = g16.image(items[(k + 1) % len(items)]["image_0"])
            tl, tr = (lambda q: g16.LAST.format(q=q)), (lambda q: g16.FIRST.format(q=q))
        else:
            sc = scenes.scene(ids[k])
            ims, qs = scenes.images(sc), [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
            other = scenes.images(scenes.scene(ids[(k + 1) % len(ids)]))[0]
            tl, tr = (lambda c: WORD["pair"]["W1"].format(c=c)), (lambda c: WORD["recall"]["W1"].format(c=c))
        return ims, [H.features([im])[0] for im in ims], other, H.features([other])[0], qs, tl, tr

    for k in range(len(ids)):
        m = collections.defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])

        def put(key, x, sc):
            m[key][x][x], m[key][x][1 - x] = float(sc[0]), float(sc[1])
        with torch.no_grad():
            ims, tf, other, fo, qs, tl, tr = item(k)
            for x in (0, 1):
                o2 = (qs[x], qs[1 - x])
                arms = {"recall": ([ims[x], ims[1 - x]], [tf[x], tf[1 - x]], tr),
                        "pair": ([ims[1 - x], ims[x]], [tf[1 - x], tf[x]], tl),
                        "harm": ([other, ims[x]], [fo, tf[x]], tl)}
                put("alone", x, P.single([encode(H, [ims[x]], tl(q), False) for q in o2], [tf[x]]))
                for arm, (im, ft, t) in arms.items():
                    if a.mode == "factorial":
                        if arm == "harm":
                            continue
                        got = B.factorial([encode(H, im, t(q), False) for q in o2], ft)
                    elif a.mode == "repair":
                        got = {}
                        for w, tmpl in (("W1", WORD["recall" if arm == "recall" else "pair"]["W1"]),
                                        ("W3", W3["recall" if arm == "recall" else "pair"])):
                            pr = ed.prepare(im, ft, tmpl, o2)
                            for n in names:
                                got[f"{w}|{n}"] = [ed.score(pr, j, th[n]) for j in (0, 1)]
                            if k < 3 and w == "W1":
                                ref = B.ask(copy.deepcopy(pr["A"]), pr["E"], pr["s"])
                                B.note("I_path", max(abs(ref[j] - float(got["W1|usual"][j])) for j in (0, 1)))
                    else:
                        use = names if arm != "harm" else BASIC
                        got = B.cells([encode(H, im, t(q), False) for q in o2], ft, use, check=k < 3)
                    for n, sc in got.items():
                        put(f"{arm}|{n}", x, sc)
        for key, v in m.items():
            S[key].append(v)
        if k in (0, 2):
            print("identities", {q: float(f"{v:.3g}") for q, v in B.ident.items()}, flush=True)
            bad = {q: v for q, v in B.ident.items() if v > lim[q]}
            assert not bad, f"identity above its limit: {bad}"
        if k < 2 or k % 10 == 9:
            print(f"item {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res.update({"timing_s": time.time() - t0, "identity": dict(B.ident), "identity_lim": lim,
                "finite": bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values()))})
    if a.smoke:
        print(json.dumps({"mode": a.mode, "model": a.model, "cells": len(S), "finite": res["finite"],
                          "s_per_item": res["timing_s"] / len(ids), "identity": res["identity"]}))
        return
    res["scores"] = {k_: np.asarray(v, float).tolist() for k_, v in S.items()}
    res["describe"] = {k_: describe(v) for k_, v in S.items()}
    json.dump(res, open(os.path.join(a.out, "s_summary.json"), "w"), default=hz.jsonable)
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
