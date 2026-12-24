"""G5 + G6: how a preceding image weakens the target's binding, and training-free fixes
(experiments/E006-before-routes/README.md).

Blank arm (primary; template T2; the dev scenes of E003). The 256-px target alone ("clean") or after a blank
1792-px image ("before": 3136 extra visual tokens; every image encoded on its own, lesson L4). Each condition runs
the prefix (every token before the target's <|vision_start|>; identical for every scene, so computed once), then
the target's tokens (its <|vision_start|> ... <|vision_end|>), then each caption, from copies of the cache.
What changes while the target's tokens are processed:
  R1_state  DeltaNet recurrent + conv states at the target's start taken from the clean prefix (no blank in them)
  R2_attn   the target's queries masked from every key of the blank image (its delimiters included), in all 6
            attention layers; the caption still sees the blank
  R5_both   R1 + R2
  R3_pos    no blank at all, but target and caption keep the positions they have after the blank (M-RoPE)
  R6_read   the target is processed as in "before", but the caption's queries are masked from the blank's keys
  R7_iso    R5 + R6: nothing reaches the target or the caption from the blank; must equal R3_pos (identity I5)
  F2_reset  DeltaNet recurrent + conv states zeroed at the target's start; F2_reset_clean: the same on clean
  F1_l4/l8  DelimScaling (Lee et al., ICLR 2026, arXiv 2602.01984): residual stream of every <|vision_start|> and
            <|vision_end|> multiplied by lambda after decoder layers 0-3, written back (as in their released code),
            for the whole sequence (prefix, target, caption); lambda 4 and 8 (their README uses 8). Not tuned.
Recovery rho_X = (mean H_X - mean H_before) / (mean H_clean - mean H_before); for R3 the share of the loss the
position shift alone reproduces, pi = (mean H_clean - mean H_R3) / (mean H_clean - mean H_before). Paired bootstrap
over scenes.

G5 c0 loss L = mean H_clean - mean H_before > 0, paired CI lower bound > 0
   c1 rho_R5 >= 0.70 with CI lower bound >= 0.40 (the loss lives in how the target's own tokens are processed)
   c2 rho_R1 >= 0.50 or rho_R2 >= 0.50 or pi_R3 >= 0.50, that one with CI lower bound > 0.20 (one route explains)
   valid only if the same-route identity checks I1, I2, I4 are < 1e-4 (lesson L1) and the cross-route check I5
   (a masked 3,141-key cache vs a 3-key one, different matrix shapes) is < 1e-3: T4 cross-route rounding was
   6.3e-5 in E001, and 1e-3 is still >1,000x below the loss being split (about 1.7 H units; lesson L2)
G6 (deployable state fix, "rewind": restore the DeltaNet recurrent + conv states saved at the first image's
   <|vision_start|> when the target's <|vision_start|> is reached; in this layout the saved state is the clean
   prefix's, so rewind = R1_state exactly)
   c1 rho_R1 >= 0.50 with CI lower bound > 0.20
   c2 replacement accuracy under R1_state >= replacement accuracy under clean - 0.02
   Logged, not gated: zero reset (F2_reset; collateral on clean: F2_reset_clean) and DelimScaling (F1).

Pair arm (exploratory, no gate; template T3): the image before the target is its swapped twin (opposite binding),
the same image, or image A of the next dev scene; on the twin prior: R1 (rewind), R2, R5, R6 (caption masked from
the prior), R1+R6, iso (R1+R2+R6), F2 and DelimScaling lambda 8.

Logged: answer-position attention shares (target object cells, target, blank, first token) per attention layer;
in the target pass, the target object cells' attention shares (blank, own image, first token); per-scene scores of
every condition; positional offset of the target after the blank; DelimScaling hit counts.
"""
import argparse
import contextlib
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness as hz  # noqa: E402
import metrics  # noqa: E402
import scenes  # noqa: E402

T3 = 'Does the last image show "{c}"? Please answer yes or no.'
BLANK = 1792
LAMBDAS = (4.0, 8.0)
SCALE_LAYERS = (0, 1, 2, 3)
BLANK_CONDS = ["clean", "before", "R1_state", "R2_attn", "R5_both", "R3_pos", "R6_read", "R7_iso", "F2_reset",
               "F2_reset_clean", "F1_l4", "F1_l8"]
PAIR_CONDS = ["T3_clean", "T3_twin", "T3_same", "T3_other", "T3_twin_R1", "T3_twin_R2", "T3_twin_R5",
              "T3_twin_R6", "T3_twin_R1R6", "T3_twin_iso", "T3_twin_F2", "T3_twin_F1_l8"]
ATT_CONDS = ["clean", "before", "R1_state", "R2_attn", "R5_both", "R3_pos", "F2_reset", "F1_l8"]


class Runner:
    """Chunked forwards on a hybrid cache, custom attention masks, state edits and DelimScaling hooks."""

    def __init__(self, H):
        self.H = H
        self.vs_id = H.cfg.vision_start_token_id
        self.ve_id = H.vision_end_id
        self.scale = None  # (lambda, global delimiter positions) while DelimScaling is on
        self.offset = 0  # global index of the first token of the chunk being run
        self.scaled = 0  # (layer, position) pairs scaled since the last reset
        for l in SCALE_LAYERS:
            H.layers[l].register_forward_hook(self._hook)

    def _hook(self, mod, args, out):
        if self.scale is None:
            return None
        lam, pos = self.scale
        hs = out[0] if isinstance(out, tuple) else out
        loc = [p - self.offset for p in pos if self.offset <= p < self.offset + hs.shape[1]]
        if loc:
            hs[:, loc] *= lam  # in place: the next layer reads the scaled residual stream
            self.scaled += len(loc)
        return None

    def delims(self, enc):
        ids = enc["input_ids"][0]
        return torch.nonzero((ids == self.vs_id) | (ids == self.ve_id)).flatten().tolist()

    @torch.no_grad()
    def run(self, cache, emb, pos, a, b, mask=None, logits=False):
        """Run tokens [a, b) on `cache` (updated in place; None = new). Returns (cache, yes/no score or None)."""
        self.offset = a
        kw = {} if mask is None else {"attention_mask": {"full_attention": mask, "linear_attention": None}}
        out = self.H.model(inputs_embeds=emb[:, a:b], position_ids=pos[:, :, a:b], cache=cache, use_cache=True,
                           logits_to_keep=1, **kw)
        return out.cache, (self.H._yn(out.logits) if logits else None)

    def mask(self, past, q, rows=None, cols=None):
        """Additive causal mask (1, 1, q, past + q); chunk-local `rows` cannot see key columns [cols[0], cols[1])."""
        dev, dt = self.H.device, self.H.dtype
        i = torch.arange(q, device=dev)[:, None]
        j = torch.arange(past + q, device=dev)[None, :]
        m = torch.zeros(q, past + q, dtype=dt, device=dev)
        m.masked_fill_(j > past + i, torch.finfo(dt).min)
        if rows is not None:
            m[torch.as_tensor(rows, device=dev), cols[0]:cols[1]] = torch.finfo(dt).min
        return m[None, None]

    def zero_gdn(self, cache):
        out = copy.deepcopy(cache)
        for i, t in enumerate(self.H.layer_types):
            if t == "linear_attention":
                l = out.layers[i]
                for k in l.recurrent_states:
                    if l.recurrent_states[k] is not None:
                        l.recurrent_states[k].zero_()
                    if l.conv_states[k] is not None:
                        l.conv_states[k].zero_()
        return out


def shares(w, groups):
    """w: (heads, rows, keys) attention probabilities -> mean share of each key group."""
    return [float(w[..., list(idx)].sum(-1).mean()) for idx in groups]


def rho(hx, hb, hc):
    d = np.mean(hc) - np.mean(hb)
    return (np.mean(hx) - np.mean(hb)) / d if d > 1e-9 else np.nan


def pi_share(h3, hb, hc):
    d = np.mean(hc) - np.mean(hb)
    return (np.mean(hc) - np.mean(h3)) / d if d > 1e-9 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--route-n", type=int, default=10)
    ap.add_argument("--blank", type=int, default=BLANK)
    ap.add_argument("--arms", default="blank,pair")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    env = hz.env_info(__file__)
    print("env", env, flush=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    ids = scenes.DEV[: a.n]
    arms = a.arms.split(",")
    na = [i for i, t in enumerate(H.layer_types) if t == "full_attention"]
    res = {"env": env, "model": a.model, "dtype": a.dtype, "scene_ids": ids, "blank_px": a.blank, "arms": arms,
           "attention_layers": na, "lambdas": LAMBDAS, "scale_layers": SCALE_LAYERS}
    blank = scenes.blank(a.blank)
    fb = H.features([blank])[0]
    res["blank_tokens"] = int(fb.shape[0])
    S = {c: [] for c in BLANK_CONDS + PAIR_CONDS}
    REP = {c: [] for c in BLANK_CONDS}
    ATT_A = {c: {i: [] for i in na} for c in ATT_CONDS}  # answer position: [cells, target, blank, first]
    ATT_T = {c: {i: [] for i in na} for c in ATT_CONDS if c not in ("clean", "R3_pos")}  # [blank, own, first]
    ident = {"I1_mask": 0.0, "I2_state_swap": 0.0, "I4_scale_1": 0.0}

    # ---------- geometry and shared prefixes (one scene as reference; asserted equal for every scene) ----------
    sc0 = scenes.scene(ids[0])
    im0 = scenes.images(sc0)[0]
    f0 = H.features([im0])[0]
    cap0 = scenes.caption(sc0["objs"])
    eb0 = H.encode([blank, im0], hz.T2.format(c=cap0))
    ec0 = H.encode([im0], hz.T2.format(c=cap0))
    (bs, be), (ts, te) = H.image_spans(eb0)
    ((tsc, tec),) = H.image_spans(ec0)
    ib, ic = eb0["input_ids"][0], ec0["input_ids"][0]
    assert ib[bs - 1] == R.vs_id and ib[be] == R.ve_id and ib[ts - 1] == R.vs_id and ib[te] == R.ve_id
    assert ic[tsc - 1] == R.vs_id and ic[tec] == R.ve_id
    s_b, e_b, s_c, e_c = ts - 1, te + 1, tsc - 1, tec + 1
    blank_cols = (bs - 1, be + 1)
    Eb0, Ec0 = H.embed(eb0, [fb, f0]), H.embed(ec0, [f0])
    shift = (Eb0[1][:, :, s_b:] - Ec0[1][:, :, s_c:])
    res["position_offset_after_blank"] = [int(shift.min()), int(shift.max())]
    res["geometry"] = {"blank_span": [bs, be], "target_span_before": [ts, te], "target_span_clean": [tsc, tec],
                       "prefix_before": s_b, "prefix_clean": s_c, "between_images": ts - 1 - (be + 1)}
    pre_ids_b, pre_ids_c = ib[:s_b].clone(), ic[:s_c].clone()
    t0 = time.time()
    prefix_before = R.run(None, *Eb0, 0, s_b)[0]
    res["timing_prefix_before_s"] = time.time() - t0
    prefix_before2 = R.run(None, *Eb0, 0, s_b)[0]  # identity check I2 (second prefill, same route)
    prefix_clean = R.run(None, *Ec0, 0, s_c)[0]
    delims_b = R.delims(eb0)
    prefix_scaled, res["scaled_hits"] = {}, {}
    for lam in LAMBDAS:
        R.scaled, R.scale = 0, (lam, delims_b)
        prefix_scaled[lam] = R.run(None, *Eb0, 0, s_b)[0]
        R.scale = None
        res["scaled_hits"][f"prefix_l{lam:g}"] = R.scaled
    # pair arm: clean single-image prefix under T3 (scene-independent)
    e3 = H.encode([im0], T3.format(c=cap0))
    ((t3s, t3e),) = H.image_spans(e3)
    s_3, e_3 = t3s - 1, t3e + 1
    pre_ids_3 = e3["input_ids"][0][:s_3].clone()
    prefix_clean3 = R.run(None, *H.embed(e3, [f0]), 0, s_3)[0]
    # scene-independent edited prefixes and masks of the blank arm
    blk = R.mask(s_b, e_b - s_b, rows=list(range(e_b - s_b)), cols=blank_cols)
    mixed = H.mix_cache(prefix_before, prefix_clean, "gdn")
    reset_before, reset_clean = R.zero_gdn(prefix_before), R.zero_gdn(prefix_clean)

    def cont(prefix, E, s, e, mask=None, scale=None, t_rows=None, t_groups=None, a_groups=None, cap_mask=False,
             cap_cols=None):
        """Target chunk [s, e) on a copy of `prefix`, then every caption of E from copies; returns
        (scores, target-pass shares per layer or None, answer shares per layer for E[0] or None)."""
        R.scale = scale
        ctx = H.capture(rows=t_rows, gdn_gates=False) if t_rows is not None else contextlib.nullcontext()
        with ctx as rec:
            cache_t = R.run(copy.deepcopy(prefix), *E[0], s, e, mask=mask)[0]
        att_t = {i: shares(rec["attn"][i], t_groups) for i in na} if t_rows is not None else None
        out, att_a = [], None
        for j, (emb, pos) in enumerate(E):
            L = emb.shape[1]
            cm = (R.mask(e, L - e, rows=list(range(L - e)), cols=cap_cols) if cap_cols is not None
                  else R.mask(e, L - e) if cap_mask else None)
            c = copy.deepcopy(cache_t) if j < len(E) - 1 else cache_t
            if j == 0 and a_groups is not None:
                with H.capture(rows=[-1], gdn_gates=False) as rec2:
                    out.append(R.run(c, emb, pos, e, L, mask=cm, logits=True)[1])
                att_a = {i: shares(rec2["attn"][i], a_groups) for i in na}
            else:
                out.append(R.run(c, emb, pos, e, L, mask=cm, logits=True)[1])
        R.scale = None
        return out, att_t, att_a

    t0 = time.time()
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
        reps = [scenes.replacement(sc, "objs"), scenes.replacement(sc, "swap")]
        tf = [H.features([im])[0] for im in ims]
        union = sorted(set(sum([m["tokens"] for m in scenes.token_masks(sc)], [])))
        if "blank" in arms:
            m = {c: [[0.0, 0.0], [0.0, 0.0]] for c in BLANK_CONDS}
            rp = {c: [False, False] for c in BLANK_CONDS}
            for x in (0, 1):
                texts = [caps[x], caps[1 - x], reps[x]]  # E[0] = the true caption of image x
                eb = [H.encode([blank, ims[x]], hz.T2.format(c=t)) for t in texts]
                ec = [H.encode([ims[x]], hz.T2.format(c=t)) for t in texts]
                for e_ in eb:
                    assert torch.equal(e_["input_ids"][0][:s_b], pre_ids_b) and H.image_spans(e_) == [(bs, be), (ts, te)]
                for e_ in ec:
                    assert torch.equal(e_["input_ids"][0][:s_c], pre_ids_c) and H.image_spans(e_) == [(tsc, tec)]
                Eb = [H.embed(e_, [fb, tf[x]]) for e_ in eb]
                Ec = [H.embed(e_, [tf[x]]) for e_ in ec]
                Er3 = []
                for (emc, pc), (_, pb) in zip(Ec, Eb):
                    assert pc.shape[-1] - s_c == pb.shape[-1] - s_b
                    Er3.append((emc, torch.cat([pc[:, :, :s_c], pb[:, :, s_b:]], -1)))
                rows_b = [1 + t for t in union]  # object cells, chunk-local in the target pass (row 0 = <|vision_start|>)
                tg_b = [range(*blank_cols), range(s_b, e_b), [0]]
                ag_b = [[ts + t for t in union], range(ts, te), range(bs, be), [0]]
                ag_c = [[tsc + t for t in union], range(tsc, tec), [], [0]]
                runs = {
                    "clean": (prefix_clean, Ec, s_c, e_c, {}),
                    "before": (prefix_before, Eb, s_b, e_b, {}),
                    "R1_state": (mixed, Eb, s_b, e_b, {}),
                    "R2_attn": (prefix_before, Eb, s_b, e_b, {"mask": blk}),
                    "R5_both": (mixed, Eb, s_b, e_b, {"mask": blk}),
                    "R3_pos": (prefix_clean, Er3, s_c, e_c, {}),
                    "R6_read": (prefix_before, Eb, s_b, e_b, {"cap_cols": blank_cols}),
                    "R7_iso": (mixed, Eb, s_b, e_b, {"mask": blk, "cap_cols": blank_cols}),
                    "F2_reset": (reset_before, Eb, s_b, e_b, {}),
                    "F2_reset_clean": (reset_clean, Ec, s_c, e_c, {}),
                }
                for lam in LAMBDAS:
                    runs[f"F1_l{lam:g}"] = (prefix_scaled[lam], Eb, s_b, e_b, {"scale": (lam, delims_b)})
                for cond, (pre, E, s, e, kw) in runs.items():
                    diag = cond in ATT_CONDS and x == 0
                    clean_like = E is Ec or E is Er3
                    if diag and cond in ATT_T:
                        kw = dict(kw, t_rows=rows_b, t_groups=tg_b)
                    if diag:
                        kw = dict(kw, a_groups=ag_c if clean_like else ag_b)
                    if cond.startswith("F1"):
                        R.scaled = 0
                    sco, att_t, att_a = cont(pre, E, s, e, **kw)
                    if cond.startswith("F1") and k == 0 and x == 0:
                        res["scaled_hits"][f"{cond}_target_and_captions"] = R.scaled
                    m[cond][x][x], m[cond][x][1 - x] = sco[0], sco[1]
                    rp[cond][x] = bool(sco[0] > sco[2])
                    if att_t is not None:
                        for i in na:
                            ATT_T[cond][i].append(att_t[i])
                    if att_a is not None:
                        for i in na:
                            ATT_A[cond][i].append(att_a[i])
                if k < a.route_n and x == 0:  # identity checks, true caption of image A, like with like (L1)
                    ref = m["before"][0][0]
                    v = cont(prefix_before, Eb[:1], s_b, e_b, mask=R.mask(s_b, e_b - s_b), cap_mask=True)[0][0]
                    ident["I1_mask"] = max(ident["I1_mask"], abs(v - ref))
                    v = cont(H.mix_cache(prefix_before, prefix_before2, "gdn"), Eb[:1], s_b, e_b)[0][0]
                    ident["I2_state_swap"] = max(ident["I2_state_swap"], abs(v - ref))
                    v = cont(prefix_before, Eb[:1], s_b, e_b, scale=(1.0, delims_b))[0][0]
                    ident["I4_scale_1"] = max(ident["I4_scale_1"], abs(v - ref))
            for c in BLANK_CONDS:
                S[c].append(m[c])
                REP[c].append(rp[c])
        if "pair" in arms:
            other = scenes.images(scenes.scene(ids[(k + 1) % len(ids)]))[0]
            fo = H.features([other])[0]
            m = {c: [[0.0, 0.0], [0.0, 0.0]] for c in PAIR_CONDS}
            for x in (0, 1):
                texts = [caps[x], caps[1 - x]]
                e3c = [H.encode([ims[x]], T3.format(c=t)) for t in texts]
                for e_ in e3c:
                    assert torch.equal(e_["input_ids"][0][:s_3], pre_ids_3)
                E3c = [H.embed(e_, [tf[x]]) for e_ in e3c]
                sco = cont(prefix_clean3, E3c, s_3, e_3)[0]
                m["T3_clean"][x][x], m["T3_clean"][x][1 - x] = sco
                for name, (pim, pf) in {"twin": (ims[1 - x], tf[1 - x]), "same": (ims[x], tf[x]),
                                        "other": (other, fo)}.items():
                    ep = [H.encode([pim, ims[x]], T3.format(c=t)) for t in texts]
                    (ps, pe), (qs, qe) = H.image_spans(ep[0])
                    s_p, e_p = qs - 1, qe + 1
                    Ep = [H.embed(e_, [pf, tf[x]]) for e_ in ep]
                    pre = R.run(None, *Ep[0], 0, s_p)[0]
                    sco = cont(pre, Ep, s_p, e_p)[0]
                    m[f"T3_{name}"][x][x], m[f"T3_{name}"][x][1 - x] = sco
                    if name == "twin":
                        pc = (ps - 1, pe + 1)
                        pblk = R.mask(s_p, e_p - s_p, rows=list(range(e_p - s_p)), cols=pc)
                        pmix = H.mix_cache(pre, prefix_clean3, "gdn")
                        dp = R.delims(ep[0])
                        R.scale = (8.0, dp)
                        pre8 = R.run(None, *Ep[0], 0, s_p)[0]
                        R.scale = None
                        for cond, (pp, kw) in {"T3_twin_R1": (pmix, {}), "T3_twin_R2": (pre, {"mask": pblk}),
                                               "T3_twin_R5": (pmix, {"mask": pblk}),
                                               "T3_twin_R6": (pre, {"cap_cols": pc}),
                                               "T3_twin_R1R6": (pmix, {"cap_cols": pc}),
                                               "T3_twin_iso": (pmix, {"mask": pblk, "cap_cols": pc}),
                                               "T3_twin_F2": (R.zero_gdn(pre), {}),
                                               "T3_twin_F1_l8": (pre8, {"scale": (8.0, dp)})}.items():
                            sco = cont(pp, Ep, s_p, e_p, **kw)[0]
                            m[cond][x][x], m[cond][x][1 - x] = sco
            for c in PAIR_CONDS:
                S[c].append(m[c])
        if (k + 1) % 10 == 0 or k == 0:
            print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["timing_s"] = time.time() - t0
    if "blank" in arms:
        ident["I5_iso_vs_pos"] = float(np.abs(np.array(S["R7_iso"]) - np.array(S["R3_pos"])).max())
    res["identity"] = ident

    # ---------------- summaries and gates ----------------
    Hs = {c: metrics.contrasts(np.array(v))[0] for c, v in S.items() if v}
    res["summary"] = {c: metrics.summary(np.array(v)) for c, v in S.items() if v}
    res["H_mean_ci"] = {c: metrics.boot(np.mean, h) for c, h in Hs.items()}
    gate = {}
    if "blank" in arms:
        hc, hb = Hs["clean"], Hs["before"]
        res["replacement_acc"] = {c: float(np.mean(v)) for c, v in REP.items()}
        res["loss"] = metrics.boot(lambda u, v: np.mean(u - v), hc, hb)
        rec_ = {c: metrics.boot(rho, Hs[c], hb, hc) for c in ("R1_state", "R2_attn", "R5_both", "R6_read", "R7_iso",
                                                             "F2_reset", "F1_l4", "F1_l8")}
        rec_["R3_pos_pi"] = metrics.boot(pi_share, Hs["R3_pos"], hb, hc)
        res["recovery"] = rec_
        res["collateral_F2_clean_ratio"] = metrics.boot(lambda u, v: np.mean(u) / np.mean(v),
                                                        Hs["F2_reset_clean"], hc)
        res["att_answer"] = {c: {str(i): np.mean(v[i], 0).tolist() for i in na if v[i]} for c, v in ATT_A.items()}
        res["att_answer_columns"] = ["target_object_cells", "target_all", "blank", "first_token"]
        res["att_target_pass"] = {c: {str(i): np.mean(v[i], 0).tolist() for i in na if v[i]}
                                  for c, v in ATT_T.items()}
        res["att_target_pass_columns"] = ["blank_with_delimiters", "own_image_with_delimiters", "first_token"]
        same_route = max(ident["I1_mask"], ident["I2_state_swap"], ident["I4_scale_1"])
        valid = same_route < 1e-4 and ident["I5_iso_vs_pos"] < 1e-3
        res["identity_limits"] = {"I1_I2_I4": 1e-4, "I5": 1e-3}
        L, r5 = res["loss"], rec_["R5_both"]
        single = {"R1_state": rec_["R1_state"], "R2_attn": rec_["R2_attn"], "R3_pos": rec_["R3_pos_pi"]}
        gate["gate/G5_valid"] = bool(valid)
        gate["gate/G5_c0"] = bool(L[1] > 0)
        gate["gate/G5_c1"] = bool(r5[0] >= 0.70 and r5[1] >= 0.40)
        gate["gate/G5_c2"] = bool(any(np.isfinite(p) and p >= 0.50 and lo > 0.20 for p, lo, hi in single.values()))
        gate["gate/G5_pass"] = all(gate[f"gate/G5_{c}"] for c in ("valid", "c0", "c1", "c2"))
        rw = rec_["R1_state"]
        gate["gate/G6_c1"] = bool(np.isfinite(rw[0]) and rw[0] >= 0.50 and rw[1] > 0.20)
        gate["gate/G6_c2"] = bool(res["replacement_acc"]["R1_state"] >= res["replacement_acc"]["clean"] - 0.02)
        gate["gate/G6_pass"] = bool(valid and gate["gate/G6_c1"] and gate["gate/G6_c2"])
    if "pair" in arms:
        h3, ht = Hs["T3_clean"], Hs["T3_twin"]
        res["pair"] = {
            "leak_other_minus_twin": metrics.boot(lambda u, v: np.mean(u - v), Hs["T3_other"], ht),
            "same_minus_twin": metrics.boot(lambda u, v: np.mean(u - v), Hs["T3_same"], ht),
            "presence_clean_minus_other": metrics.boot(lambda u, v: np.mean(u - v), h3, Hs["T3_other"]),
            "loss_clean_minus_twin": metrics.boot(lambda u, v: np.mean(u - v), h3, ht),
            "recovery_twin": {c: metrics.boot(rho, Hs[f"T3_twin_{c}"], ht, h3)
                              for c in ("R1", "R2", "R5", "R6", "R1R6", "iso", "F2", "F1_l8")},
        }
    res.update(gate)
    res["scores"] = S
    res["wall_s"] = time.time() - t_start
    with open(os.path.join(a.out, "g5_summary.json"), "w") as f:
        json.dump(res, f, indent=1, default=hz.jsonable)
    print("identity", ident, flush=True)
    if "blank" in arms:
        print("loss", res["loss"], "recovery", {k_: [round(v, 3) for v in vv] for k_, vv in res["recovery"].items()},
              flush=True)
    if "pair" in arms:
        print("pair", res["pair"], flush=True)
    print("GATE", gate, flush=True)


if __name__ == "__main__":
    main()
