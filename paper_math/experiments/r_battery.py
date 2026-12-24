"""R battery (math paper, response to the early reviews): what carries the order effect, measured on held-out scenes.
Pre-registration: paper_v4_math/experiments/README.md, section "R battery" (written before any R run).
Theory: BindingTheory/Hybrid/Interface.lean (the question sees earlier tokens only through an interface),
DeltaRule.lean (`run_sub`: S_end(S) = S_end(S0) + (S - S0) Phi), Metric.lean, Twin.lean (`donor_mirror`).

Layout as T1 (format U, twin images P then Q, chat prefix [0, 3)). S0 = DeltaNet recurrent matrices + conv buffers
after the chat prefix. O = image A of the next scene in the list (donor), SO = the DeltaNet states after the prefix
and O's block in its own sequence (as E015). Arms: recall (question about the first image, Q = P's twin) and pair
(question about the last image, P = Q's twin); quadruple rows = the asked-about image, columns = captions.

Cells (scores per caption; every cell in both arms unless noted):
  KEY (T1 switches; 1 = channel closed, order y=yst, a=att, z=zst, p=pos):
    none (all closed), o_y, o_z, o_yz, o_ap, o_yap, rw (= y closed), usual.
  MEDIATORS (a, p, z open). The question can depend on Q's block only through the interface (Interface.lean):
    K  the attention-layer key/value entries of Q's tokens,
    W  the DeltaNet matrices' fresh writes F(S0; in), in = the block's kernel inputs,
    T  the pass-through of P's state, (S_P - S0) Phi(in) (DeltaRule.run_sub), and
    C  the DeltaNet conv buffers at the end of Q's block.
    Cell m_KWTC (each bit 1 = as in the usual pass, 0 = as in the rewound pass rw): attention KV from the usual or
    rewound Q block; matrix = F(S0; in_W) + T * (F(S_P; in_W) - F(S0; in_W)) with in_W the usual (W=1) or rewound
    (W=0) block's kernel inputs; conv buffer from the usual or rewound block. m_1111 = usual, m_0000 = rw.
    F(S0; in_usual) and F(S_P; in_rw) are the model's own kernel replayed on recorded inputs (as T3.b).
    Also z_M (question gets S0's matrices, usual conv buffers) and z_C (usual matrices, S0's conv buffers).
  DONOR: swap (P from SO, Q from S0, as E015), swap_z (+ question from S0), swap_a (+ Q cannot attend to P),
    swap_full (z closed, a closed, Q's positions tied to P's: the premises of Twin.donor_mirror), sw_other (P from S0,
    Q from SO), sw_other_full_rev (sw_other with z, a closed, tied, on the images in reverse order): by the theorem
    sw_other_full_rev on (u, v) is the same computation as swap_full on (v, u), score for score.
  ALONE (pair wording only, as T2): the asked-about image alone; alone, alone_z (question from the prefix state),
    alone_zM (matrices only), alone_zC (conv buffers only).
  TEMPLATE W3 (a paraphrase never used before): KEY cells only, both arms.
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
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
sys.path.insert(0, os.path.join(ROOT, "code"))
import transformers.models.qwen3_5.modeling_qwen3_5 as mq  # noqa: E402

import harness as hz  # noqa: E402
import scenes  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import C0, WORD, Probe, describe, encode  # noqa: E402

KEY = {"none": (1, 1, 1, 1), "o_y": (0, 1, 1, 1), "o_z": (1, 1, 0, 1), "o_yz": (0, 1, 0, 1), "o_ap": (1, 0, 1, 0),
       "o_yap": (0, 0, 1, 0), "rw": (1, 0, 0, 0), "usual": (0, 0, 0, 0)}  # (rY, mY, rZ, tie), 1 = closed
MED = [f"m_{k}{w}{t}{c}" for k in (0, 1) for w in (0, 1) for t in (0, 1) for c in (0, 1)]
DONOR = ["swap", "swap_z", "swap_a", "swap_full", "sw_other", "sw_other_full_rev"]
ALONE = ["alone", "alone_z", "alone_zM", "alone_zC"]
W3 = {"recall": 'Look at the image that comes first. Does it show "{c}"? Please answer yes or no.',
      "pair": 'Look at the image that comes last. Does it show "{c}"? Please answer yes or no.'}


class Recorder:
    """Wraps transformers' chunked gated-delta kernel (a module global) to keep each call's inputs (as T3)."""

    def __init__(self):
        self.chunk, self.rec = mq.torch_chunk_gated_delta_rule, mq.torch_recurrent_gated_delta_rule
        self.on, self.calls, self.n_recurrent = False, [], 0
        mq.torch_chunk_gated_delta_rule, mq.torch_recurrent_gated_delta_rule = self._chunk, self._rec

    def _chunk(self, query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
               use_qk_l2norm_in_kernel=False, **kw):
        out = self.chunk(query, key, value, g=g, beta=beta, chunk_size=chunk_size, initial_state=initial_state,
                         output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
        if self.on:
            self.calls.append({"raw": (query, key, value, g, beta), "kw": dict(kw), "chunk": chunk_size,
                               "l2": use_qk_l2norm_in_kernel})
        return out

    def _rec(self, *a, **k):
        if self.on:
            self.n_recurrent += 1
        return self.rec(*a, **k)

    def replay(self, call, init):
        q, k, v, g, b = call["raw"]
        return self.chunk(q, k, v, g=g, beta=b, chunk_size=call["chunk"], initial_state=init, output_final_state=True,
                          use_qk_l2norm_in_kernel=call["l2"], **call["kw"])[1]


def _slot(d):
    ks = list(d)
    assert len(ks) == 1, ks
    return ks[0]


def get_gdn(cache, i):
    L = cache.layers[i]
    return L.recurrent_states[_slot(L.recurrent_states)], L.conv_states[_slot(L.conv_states)]


def set_gdn(cache, i, rec=None, conv=None):
    L = cache.layers[i]
    if rec is not None:
        L.recurrent_states[_slot(L.recurrent_states)] = rec
    if conv is not None:
        L.conv_states[_slot(L.conv_states)] = conv


class Battery:
    def __init__(self, H, R, P, rec):
        self.H, self.R, self.P, self.rec = H, R, P, rec
        self.lin = [i for i, t in enumerate(H.layer_types) if t == "linear_attention"]
        self.ident = collections.defaultdict(float)

    def note(self, key, val):
        self.ident[key] = max(self.ident[key], float(val))

    def q(self, base, E, e_q):
        """Scores of every text of E from copies of `base` (the cache at the end of the second block)."""
        out = []
        for j, (emb_j, pos_j) in enumerate(E):
            c = copy.deepcopy(base) if j < len(E) - 1 else base
            out.append(self.R.run(c, emb_j, pos_j, e_q, emb_j.shape[1], logits=True)[1])
        return out

    def block(self, start, emb, pos, s, e, mask=None, record=False):
        if record:
            self.rec.calls, self.rec.on = [], True
        c = self.R.run(start, emb, pos, s, e, mask=mask)[0]
        if record:
            self.rec.on = False
            assert len(self.rec.calls) == len(self.lin), (len(self.rec.calls), len(self.lin))
            return c, self.rec.calls
        return c

    def two(self, encs, feats, cO, names):
        """{cell: [score per text]} for block P = feats[0], Q = feats[1]; cO = the donor cache (prefix + O)."""
        H, R = self.H, self.R
        g = self.P.layout(encs[0])
        s_p, lq, s_q, e_q = g["s_p"], g["lq"], g["s_q"], g["e_q"]
        assert s_p == C0 and s_q == lq and e_q - s_q == lq - s_p, g
        for e_ in encs:
            assert torch.equal(e_["input_ids"][0][:e_q], encs[0]["input_ids"][0][:e_q])
        E = [H.embed(e_, feats) for e_ in encs]
        emb, pos = E[0]
        nq = e_q - s_q
        S0 = R.run(None, emb, pos, 0, C0)[0]
        A = R.run(copy.deepcopy(S0), emb, pos, C0, lq)[0]  # P from S0
        mask = R.mask(s_q, nq, rows=list(range(nq)), cols=(s_p, lq))
        ptie = pos.clone()
        ptie[:, :, s_q:e_q] = pos[:, :, s_p:lq]
        out, blocks = {}, {}

        def qblock(key):  # (rY, mY, tie) -> cache at the end of Q's block (KEY cells)
            if key not in blocks:
                rY, mY, tie = key
                start = H.mix_cache(A, S0, "gdn") if rY else copy.deepcopy(A)
                rec = key in ((0, 0, 0), (1, 0, 0)) and any(n.startswith(("m_", "z_")) for n in names)
                r = self.block(start, emb, ptie if tie else pos, s_q, e_q, mask=mask if mY else None, record=rec)
                blocks[key] = r
            r = blocks[key]
            return r[0] if isinstance(r, tuple) else r

        for name in names:
            if name in KEY:
                rY, mY, rZ, tie = KEY[name]
                base = qblock((rY, mY, tie))
                out[name] = self.q(H.mix_cache(base, S0, "gdn") if rZ else copy.deepcopy(base), E, e_q)
        if any(n.startswith(("m_", "z_")) for n in names):
            cf, calls_f = blocks[(0, 0, 0)] if isinstance(blocks.get((0, 0, 0)), tuple) else (None, None)
            if cf is None:
                blocks.pop((0, 0, 0), None)
                qblock((0, 0, 0))
                cf, calls_f = blocks[(0, 0, 0)]
            cc, calls_c = blocks[(1, 0, 0)] if isinstance(blocks.get((1, 0, 0)), tuple) else (None, None)
            if cc is None:
                blocks.pop((1, 0, 0), None)
                qblock((1, 0, 0))
                cc, calls_c = blocks[(1, 0, 0)]
            mats = {}
            for li, i in enumerate(self.lin):
                SP, _ = get_gdn(A, i)
                Z0, conv0 = get_gdn(S0, i)
                Ff, convf = get_gdn(cf, i)
                Fc, convc = get_gdn(cc, i)
                Xf0 = self.rec.replay(calls_f[li], Z0.clone()).to(Ff.dtype)  # F(S0; in_usual)
                XcP = self.rec.replay(calls_c[li], SP.clone()).to(Fc.dtype)  # F(S_P; in_rw)
                rf = self.rec.replay(calls_f[li], SP.clone()).to(Ff.dtype)  # replay identity
                rc = self.rec.replay(calls_c[li], Z0.clone()).to(Fc.dtype)
                self.note("I_replay_rel", max(float((rf.float() - Ff.float()).norm() / Ff.float().norm()),
                                             float((rc.float() - Fc.float()).norm() / Fc.float().norm())))
                mats[i] = {(1, 1): Ff, (1, 0): Xf0, (0, 1): XcP, (0, 0): Fc, "conv": {1: convf, 0: convc},
                           "Z0": Z0, "conv0": conv0}
            for name in names:
                if name.startswith("m_"):
                    kv, wr, pt, cv = (int(ch) for ch in name[2:])
                    base = copy.deepcopy(cf if kv else cc)
                    for i in self.lin:
                        set_gdn(base, i, rec=mats[i][(wr, pt)].clone(), conv=mats[i]["conv"][cv].clone())
                    out[name] = self.q(base, E, e_q)
                elif name in ("z_M", "z_C"):
                    base = copy.deepcopy(cf)
                    for i in self.lin:
                        if name == "z_M":
                            set_gdn(base, i, rec=mats[i]["Z0"].clone())
                        else:
                            set_gdn(base, i, conv=mats[i]["conv0"].clone())
                    out[name] = self.q(base, E, e_q)
        if any(n in DONOR for n in names):
            AO = R.run(H.mix_cache(S0, cO, "gdn"), emb, pos, C0, lq)[0]  # P from SO
            fromS0 = H.mix_cache(AO, S0, "gdn")
            for name in names:
                if name == "swap":
                    out[name] = self.q(self.block(copy.deepcopy(fromS0), emb, pos, s_q, e_q), E, e_q)
                elif name == "swap_z":
                    c = self.block(copy.deepcopy(fromS0), emb, pos, s_q, e_q)
                    out[name] = self.q(H.mix_cache(c, S0, "gdn"), E, e_q)
                elif name == "swap_a":
                    out[name] = self.q(self.block(copy.deepcopy(fromS0), emb, pos, s_q, e_q, mask=mask), E, e_q)
                elif name == "swap_full":
                    c = self.block(copy.deepcopy(fromS0), emb, ptie, s_q, e_q, mask=mask)
                    out[name] = self.q(H.mix_cache(c, S0, "gdn"), E, e_q)
                elif name == "sw_other":
                    out[name] = self.q(self.block(H.mix_cache(A, cO, "gdn"), emb, pos, s_q, e_q), E, e_q)
        return out

    def rev_full(self, encs_rev, feats_rev, cO):
        """sw_other_full on the images in reverse order (P' = feats_rev[0] from S0, Q' from SO; z, a closed, tied)."""
        H, R = self.H, self.R
        g = self.P.layout(encs_rev[0])
        s_p, lq, s_q, e_q = g["s_p"], g["lq"], g["s_q"], g["e_q"]
        E = [H.embed(e_, feats_rev) for e_ in encs_rev]
        emb, pos = E[0]
        nq = e_q - s_q
        S0 = R.run(None, emb, pos, 0, C0)[0]
        A = R.run(copy.deepcopy(S0), emb, pos, C0, lq)[0]
        ptie = pos.clone()
        ptie[:, :, s_q:e_q] = pos[:, :, s_p:lq]
        mask = R.mask(s_q, nq, rows=list(range(nq)), cols=(s_p, lq))
        c = self.block(H.mix_cache(A, cO, "gdn"), emb, ptie, s_q, e_q, mask=mask)
        return self.q(H.mix_cache(c, S0, "gdn"), E, e_q)

    def alone(self, encs, feat):
        H, R = self.H, self.R
        (ps, pe), = H.image_spans(encs[0])
        s_p, e_p = ps - 1, pe + 1
        E = [H.embed(e_, [feat]) for e_ in encs]
        emb, pos = E[0]
        pre = R.run(None, emb, pos, 0, s_p)[0]
        c = R.run(copy.deepcopy(pre), emb, pos, s_p, e_p)[0]
        out = {"alone": self.q(copy.deepcopy(c), E, e_p), "alone_z": self.q(H.mix_cache(c, pre, "gdn"), E, e_p)}
        for name in ("alone_zM", "alone_zC"):
            base = copy.deepcopy(c)
            for i in self.lin:
                z, cv = get_gdn(pre, i)
                set_gdn(base, i, rec=z.clone() if name == "alone_zM" else None,
                        conv=cv.clone() if name == "alone_zC" else None)
            out[name] = self.q(base, E, e_p)
        return out


def state_after_block(H, R, img, feat):
    enc = encode(H, [img], WORD["recall"]["W1"].format(c="x"), False)
    (ps, pe), = H.image_spans(enc)
    emb, pos = H.embed(enc, [feat])
    return R.run(None, emb, pos, 0, pe + 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="test", choices=("dev", "test"))
    ap.add_argument("--seed0", type=int, default=3600, help="first scene seed")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--cells", default="all", choices=("all", "core"),
                    help="core = KEY + mediators + z_M/z_C + swap/swap_z + alone/alone_z (4B)")
    ap.add_argument("--w3", type=int, default=1, help="also run the W3 template on the KEY cells")
    ap.add_argument("--smoke", action="store_true", help="identities, timing and finiteness only; no score printed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rec = Recorder()
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    P = Probe(H, R)
    B = Battery(H, R, P, rec)
    pool = scenes.DEV if a.split == "dev" else scenes.TEST
    ids = [s for s in pool if s >= a.seed0][:a.n]
    assert len(ids) == a.n, (len(ids), a.n)
    two_names = list(KEY) + MED + ["z_M", "z_C"]
    if a.cells == "all":
        two_names += [d for d in DONOR if d != "sw_other_full_rev"]
        alone_names = ALONE
    else:
        two_names += ["swap", "swap_z"]
        alone_names = ["alone", "alone_z"]

    def sha(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    res = {"model": a.model, "dtype": a.dtype, "device": a.device, "split": a.split, "scene_ids": ids,
           "cells": a.cells, "w3": a.w3, "two_names": two_names, "alone_names": alone_names, "W3": W3,
           "env": hz.env_info(os.path.join(ROOT, "code", "qwen", "g10.py")),
           "sha256": {f: sha(os.path.join(HERE, f)) for f in ("r_battery.py", "README.md")}}
    S = collections.defaultdict(list)
    t0 = time.time()
    fp32 = a.dtype == "float32"
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
        tf = [H.features([im])[0] for im in ims]
        other = scenes.images(scenes.scene(ids[(k + 1) % len(ids)]))[0]
        cO = state_after_block(H, R, other, H.features([other])[0])
        m = collections.defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])

        def put(key, x, scs):
            m[key][x][x], m[key][x][1 - x] = scs[0], scs[1]
        for x in (0, 1):
            for arm, order in (("recall", (x, 1 - x)), ("pair", (1 - x, x))):
                texts = [WORD[arm]["W1"].format(c=t) for t in (caps[x], caps[1 - x])]
                imgs, fts = [ims[i] for i in order], [tf[i] for i in order]
                out = B.two([encode(H, imgs, t, False) for t in texts], fts, cO, two_names)
                for nm, scs in out.items():
                    put(f"{arm}|W1|{nm}", x, scs)
                if a.cells == "all":
                    scs = B.rev_full([encode(H, imgs[::-1], t, False) for t in texts], fts[::-1], cO)
                    put(f"{arm}|W1|sw_other_full_rev", x, scs)
                if a.w3:
                    tw = [W3[arm].format(c=t) for t in (caps[x], caps[1 - x])]
                    out = B.two([encode(H, imgs, t, False) for t in tw], fts, cO, list(KEY))
                    for nm, scs in out.items():
                        put(f"{arm}|W3|{nm}", x, scs)
            tp = [WORD["pair"]["W1"].format(c=t) for t in (caps[x], caps[1 - x])]
            out = B.alone([encode(H, [ims[x]], t, False) for t in tp], tf[x])
            for nm in alone_names:
                put(f"alone|W1|{nm}", x, out[nm])
        # identities on this scene: m_1111 = usual, m_0000 = rw
        for arm in ("recall", "pair"):
            u, r = np.asarray(m[f"{arm}|W1|usual"]), np.asarray(m[f"{arm}|W1|rw"])
            B.note("I_m1111_usual", np.abs(np.asarray(m[f"{arm}|W1|m_1111"]) - u).max())
            B.note("I_m0000_rw", np.abs(np.asarray(m[f"{arm}|W1|m_0000"]) - r).max())
            if a.cells == "all":
                # donor mirror (Twin.donor_mirror): both cells give the image stored in row x the donor state and the
                # other image S0, in opposite slots; with z, a closed and tied positions they are one computation,
                # so the stored scores agree entry by entry (in the reversed layout's own quadruple, H flips sign).
                sf, sr = np.asarray(m[f"{arm}|W1|swap_full"]), np.asarray(m[f"{arm}|W1|sw_other_full_rev"])
                B.note("I_donor_mirror", np.abs(sf - sr).max())
        for key, v in m.items():
            S[key].append(v)
        if k == 0 or a.smoke:
            print("identities", {k_: float(f"{v_:.3g}") for k_, v_ in B.ident.items()}, flush=True)
        print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    lim_same = 1e-4 if fp32 else 1e-3
    lim_route = 1e-4 if fp32 else 0.10
    LIM = {"I_m1111_usual": lim_same, "I_m0000_rw": lim_same, "I_replay_rel": 1e-4 if fp32 else 1e-2,
           "I_donor_mirror": lim_route}
    res["timing_s"] = time.time() - t0
    res["s_per_scene"] = res["timing_s"] / len(ids)
    res["identity"] = dict(B.ident)
    res["identity_lim"] = LIM
    res["identity_ok"] = bool(all(v <= LIM[k_] for k_, v in B.ident.items()))
    res["n_recurrent_calls"] = rec.n_recurrent
    res["finite"] = bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values()))
    if a.smoke:
        print(json.dumps({k_: res[k_] for k_ in ("identity", "identity_ok", "finite", "s_per_scene",
                                                  "n_recurrent_calls")}, indent=1))
        return
    res["scores"] = {k_: np.asarray(v, float).tolist() for k_, v in S.items()}
    res["describe"] = {k_: describe(v) for k_, v in S.items()}
    json.dump(res, open(os.path.join(a.out, "r_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
