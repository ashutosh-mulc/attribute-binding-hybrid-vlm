"""E007: confirmatory tier for the before-image effects on Qwen3.5 (experiments/E007-confirm/README.md).

Machinery as E006 (code/qwen/g5.py, imported): every image encoded on its own (lesson L4); each condition runs a
prefix (every token before an image's <|vision_start|>), that image's tokens, then each caption from copies of the
cache. Rewind: the DeltaNet recurrent + conv states at an image's <|vision_start|> are replaced by those saved at
the first image's <|vision_start|> (here the 3-token chat prefix); the attention KV is not touched.

Arms
  blank   T2 'Does the input show': target alone (clean) or after a blank 1792-px image; conditions as E006.
  pair    T3 'Does the last image show': the earlier image is the target's twin, the same image, or image A of the
          next scene ("other"); twin conditions as E006; other (new): R1 (rewind), R6 (caption masked from the
          earlier image), R1R6.
  recall  T4 'Does the first image show' (new): the question is about the FIRST image P; the second image Q is
          image A of the next scene ("other") or P's twin ("twin", exploratory); Q processed as usual or with the
          rewind at its <|vision_start|>; "alone" = P only. Quadruple rows = P in {A, B}, columns = captions A, B;
          replacement = P's true caption with object 0's colour replaced by a colour absent from the scene.
Identities: same-route I1, I2, I4 (blank arm, as E006), I6 (no-op custom masks vs the default mask) and I7 (DeltaNet
states from a second prefill) in the pair layout, on --route-n scenes; cross-route I5 = R7_iso vs R3_pos over all
scores. Limits by dtype: float32 1e-4 / 1e-3 (E006), float16 1e-3 / 0.10. DelimScaling scores are left out of the
finiteness check (lambda x the residual stream can exceed the float16 range) and logged separately.
--tier gate: gate/G7_*, gate/G8_* (pair + recall arms); --tier main: main/M1..M8 for the arms run.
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
from g5 import ATT_CONDS, BLANK, BLANK_CONDS, LAMBDAS, SCALE_LAYERS, T3, Runner, pi_share, rho, shares  # noqa: E402

T4 = 'Does the first image show "{c}"? Please answer yes or no.'
PAIR_CONDS = ["T3_clean", "T3_twin", "T3_same", "T3_other", "T3_twin_R1", "T3_twin_R2", "T3_twin_R5",
              "T3_twin_R6", "T3_twin_R1R6", "T3_twin_iso", "T3_twin_F2", "T3_twin_F1_l8", "T3_other_R1",
              "T3_other_R6", "T3_other_R1R6"]
RECALL_CONDS = ["T4_alone", "T4_other", "T4_other_rw", "T4_twin", "T4_twin_rw"]
F1_CONDS = ("F1_l4", "F1_l8", "T3_twin_F1_l8")
LIMITS = {"float32": (1e-4, 1e-3), "float16": (1e-3, 0.10)}


def ratio(u, v):
    d = np.mean(v)
    return np.mean(u) / d if abs(d) > 1e-9 else np.nan


def fin(*xs):
    return all(np.isfinite(x) for x in xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32", choices=sorted(LIMITS))
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--route-n", type=int, default=10)
    ap.add_argument("--blank", type=int, default=BLANK)
    ap.add_argument("--arms", default="blank,pair,recall")
    ap.add_argument("--tier", default="none", choices=["none", "gate", "main"])
    ap.add_argument("--feat-check", type=int, default=0, help="scenes for the plain-vs-feature-path check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    if a.dtype == "float16" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    env = hz.env_info(__file__)
    print("env", env, flush=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    pool = scenes.DEV if a.split == "dev" else scenes.TEST
    ids = pool[a.start:a.start + a.n]
    assert len(ids) == a.n, (len(ids), a.n)
    arms = a.arms.split(",")
    assert set(arms) <= {"blank", "pair", "recall"}, arms
    assert a.tier != "gate" or {"pair", "recall"} <= set(arms), "the gate tier (G7, G8) needs the pair and recall arms"
    lim_same, lim_cross = LIMITS[a.dtype]
    na = [i for i, t in enumerate(H.layer_types) if t == "full_attention"]
    res = {"env": env, "model": a.model, "dtype": a.dtype, "split": a.split, "scene_ids": ids, "arms": arms,
           "tier": a.tier, "blank_px": a.blank, "n_layers": len(H.layer_types), "attention_layers": na,
           "lambdas": LAMBDAS, "scale_layers": SCALE_LAYERS,
           "limits": {"same_route": lim_same, "cross_route": lim_cross}}
    conds = ((BLANK_CONDS if "blank" in arms else []) + (PAIR_CONDS if "pair" in arms else [])
             + (RECALL_CONDS if "recall" in arms else []))
    S = {c: [] for c in conds}
    REP = {c: [] for c in BLANK_CONDS}
    REP4 = {c: [] for c in RECALL_CONDS}
    ATT_A = {c: {i: [] for i in na} for c in ATT_CONDS}  # answer position: [cells, target, blank, first]
    ATT_T = {c: {i: [] for i in na} for c in ATT_CONDS if c not in ("clean", "R3_pos")}  # [blank, own, first]
    ident = {}
    if "blank" in arms:
        ident.update(I1_mask=0.0, I2_state_swap=0.0, I4_scale_1=0.0)
    if "pair" in arms:
        ident.update(I6_mask_pair=0.0, I7_state_swap_pair=0.0)

    def upd(key, v):  # running max that keeps a NaN once seen (Python's max would drop it)
        ident[key] = float(np.max([ident[key], v]))

    t_arm = {k: 0.0 for k in arms}

    # ---------- reference geometry (one scene; asserted equal for every scene) ----------
    sc0 = scenes.scene(ids[0])
    im0 = scenes.images(sc0)[0]
    f0 = H.features([im0])[0]
    cap0 = scenes.caption(sc0["objs"])
    if a.feat_check:  # the harness's per-image feature injection vs the plain HF forward (single image, T1)
        fc = []
        for sid in ids[:a.feat_check]:
            scf = scenes.scene(sid)
            imf = scenes.images(scf)[0]
            encf = H.encode([imf], hz.T1.format(c=scenes.caption(scf["objs"])))
            fc.append(abs(H.score_plain(encf) - H.score_feats(encf, H.features([imf]))))
        res["feature_path_max_delta"] = float(np.max(fc))
    if "blank" in arms:
        blank = scenes.blank(a.blank)
        fb = H.features([blank])[0]
        res["blank_tokens"] = int(fb.shape[0])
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
        blk = R.mask(s_b, e_b - s_b, rows=list(range(e_b - s_b)), cols=blank_cols)
        mixed = H.mix_cache(prefix_before, prefix_clean, "gdn")
        reset_before, reset_clean = R.zero_gdn(prefix_before), R.zero_gdn(prefix_clean)
    if "pair" in arms:  # clean single-image prefix under T3 (scene-independent)
        e3 = H.encode([im0], T3.format(c=cap0))
        ((t3s, t3e),) = H.image_spans(e3)
        s_3, e_3 = t3s - 1, t3e + 1
        pre_ids_3 = e3["input_ids"][0][:s_3].clone()
        prefix_clean3 = R.run(None, *H.embed(e3, [f0]), 0, s_3)[0]
    if "recall" in arms:  # the same for T4; its state is also the rewind state of the recall arm
        e4 = H.encode([im0], T4.format(c=cap0))
        ((t4s, t4e),) = H.image_spans(e4)
        s_4, e_4 = t4s - 1, t4e + 1
        pre_ids_4 = e4["input_ids"][0][:s_4].clone()
        prefix_clean4 = R.run(None, *H.embed(e4, [f0]), 0, s_4)[0]

    def cont(prefix, E, s, e, mask=None, scale=None, t_rows=None, t_groups=None, a_groups=None, cap_mask=False,
             cap_cols=None):
        """Image chunk [s, e) on a copy of `prefix`, then every caption of E from copies; returns
        (scores, image-pass shares per layer or None, answer shares per layer for E[0] or None)."""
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
        if "pair" in arms or "recall" in arms:
            other = scenes.images(scenes.scene(ids[(k + 1) % len(ids)]))[0]
            fo = H.features([other])[0]
        if "blank" in arms:
            t1 = time.time()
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
                    upd("I1_mask", abs(v - ref))
                    v = cont(H.mix_cache(prefix_before, prefix_before2, "gdn"), Eb[:1], s_b, e_b)[0][0]
                    upd("I2_state_swap", abs(v - ref))
                    v = cont(prefix_before, Eb[:1], s_b, e_b, scale=(1.0, delims_b))[0][0]
                    upd("I4_scale_1", abs(v - ref))
            for c in BLANK_CONDS:
                S[c].append(m[c])
                REP[c].append(rp[c])
            t_arm["blank"] += time.time() - t1
        if "pair" in arms:
            t1 = time.time()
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
                    assert ps - 1 == s_3  # the earlier image starts right after the chat prefix
                    s_p, e_p = qs - 1, qe + 1
                    Ep = [H.embed(e_, [pf, tf[x]]) for e_ in ep]
                    pre = R.run(None, *Ep[0], 0, s_p)[0]
                    sco = cont(pre, Ep, s_p, e_p)[0]
                    m[f"T3_{name}"][x][x], m[f"T3_{name}"][x][1 - x] = sco
                    pc = (ps - 1, pe + 1)
                    if name == "twin":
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
                    if name == "other":
                        pmix = H.mix_cache(pre, prefix_clean3, "gdn")
                        for cond, (pp, kw) in {"T3_other_R1": (pmix, {}), "T3_other_R6": (pre, {"cap_cols": pc}),
                                               "T3_other_R1R6": (pmix, {"cap_cols": pc})}.items():
                            sco = cont(pp, Ep, s_p, e_p, **kw)[0]
                            m[cond][x][x], m[cond][x][1 - x] = sco
                        if k < a.route_n and x == 0:  # identities in the pair layout (same route, L1)
                            ref = m["T3_other"][0][0]
                            v = cont(pre, Ep[:1], s_p, e_p, mask=R.mask(s_p, e_p - s_p), cap_mask=True)[0][0]
                            upd("I6_mask_pair", abs(v - ref))
                            pre2 = R.run(None, *Ep[0], 0, s_p)[0]
                            v = cont(H.mix_cache(pre, pre2, "gdn"), Ep[:1], s_p, e_p)[0][0]
                            upd("I7_state_swap_pair", abs(v - ref))
            for c in PAIR_CONDS:
                S[c].append(m[c])
            t_arm["pair"] += time.time() - t1
        if "recall" in arms:
            t1 = time.time()
            m = {c: [[0.0, 0.0], [0.0, 0.0]] for c in RECALL_CONDS}
            rp = {c: [False, False] for c in RECALL_CONDS}
            for x in (0, 1):
                texts = [caps[x], caps[1 - x], reps[x]]  # about the FIRST image P = image x
                ea = [H.encode([ims[x]], T4.format(c=t)) for t in texts]
                for e_ in ea:
                    assert torch.equal(e_["input_ids"][0][:s_4], pre_ids_4)
                Ea = [H.embed(e_, [tf[x]]) for e_ in ea]
                sco = cont(prefix_clean4, Ea, s_4, e_4)[0]
                m["T4_alone"][x][x], m["T4_alone"][x][1 - x] = sco[0], sco[1]
                rp["T4_alone"][x] = bool(sco[0] > sco[2])
                for name, (qim, qf) in {"other": (other, fo), "twin": (ims[1 - x], tf[1 - x])}.items():
                    eq = [H.encode([ims[x], qim], T4.format(c=t)) for t in texts]
                    (ps, pe), (qs, qe) = H.image_spans(eq[0])
                    assert ps - 1 == s_4 and torch.equal(eq[0]["input_ids"][0][:s_4], pre_ids_4)
                    s_q, e_q = qs - 1, qe + 1
                    Eq = [H.embed(e_, [tf[x], qf]) for e_ in eq]
                    pre = R.run(None, *Eq[0], 0, s_q)[0]
                    rw = H.mix_cache(pre, prefix_clean4, "gdn")
                    for cond, pp in {f"T4_{name}": pre, f"T4_{name}_rw": rw}.items():
                        sco = cont(pp, Eq, s_q, e_q)[0]
                        m[cond][x][x], m[cond][x][1 - x] = sco[0], sco[1]
                        rp[cond][x] = bool(sco[0] > sco[2])
            for c in RECALL_CONDS:
                S[c].append(m[c])
                REP4[c].append(rp[c])
            t_arm["recall"] += time.time() - t1
        if (k + 1) % 10 == 0 or k == 0:
            print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["timing_s"] = time.time() - t0
    res["timing_arm_s"] = t_arm
    res["s_per_scene"] = res["timing_s"] / len(ids)
    if "blank" in arms:
        ident["I5_iso_vs_pos"] = float(np.abs(np.array(S["R7_iso"]) - np.array(S["R3_pos"])).max())
    res["identity"] = ident

    # ---------------- validity ----------------
    res["finite"] = bool(all(np.all(np.isfinite(np.array(v, dtype=float))) for c, v in S.items()
                             if v and c not in F1_CONDS))
    res["finite_F1"] = {c: bool(np.all(np.isfinite(np.array(S[c], dtype=float)))) for c in F1_CONDS if S.get(c)}
    same = [v for key, v in ident.items() if key != "I5_iso_vs_pos"]
    res["identity_same_route_max"] = float(np.max(same)) if same else 0.0
    valid = bool(res["finite"] and res["identity_same_route_max"] < lim_same
                 and ident.get("I5_iso_vs_pos", 0.0) < lim_cross)
    res["valid"] = valid

    # ---------------- summaries ----------------
    Hs = {c: metrics.contrasts(np.array(v))[0] for c, v in S.items() if v}
    res["summary"] = {c: metrics.summary(np.array(v)) for c, v in S.items() if v}
    res["H_mean_ci"] = {c: metrics.boot(np.mean, h) for c, h in Hs.items()}
    if "blank" in arms:
        hc, hb = Hs["clean"], Hs["before"]
        res["replacement_acc"] = {c: float(np.mean(v)) for c, v in REP.items()}
        res["loss"] = metrics.boot(lambda u, v: np.mean(u - v), hc, hb)
        rec_ = {c: metrics.boot(rho, Hs[c], hb, hc) for c in ("R1_state", "R2_attn", "R5_both", "R6_read", "R7_iso",
                                                             "F2_reset", "F1_l4", "F1_l8")}
        rec_["R3_pos_pi"] = metrics.boot(pi_share, Hs["R3_pos"], hb, hc)
        res["recovery"] = rec_
        res["collateral_F2_clean_ratio"] = metrics.boot(ratio, Hs["F2_reset_clean"], hc)
        res["att_answer"] = {c: {str(i): np.mean(v[i], 0).tolist() for i in na if v[i]} for c, v in ATT_A.items()}
        res["att_answer_columns"] = ["target_object_cells", "target_all", "blank", "first_token"]
        res["att_target_pass"] = {c: {str(i): np.mean(v[i], 0).tolist() for i in na if v[i]}
                                  for c, v in ATT_T.items()}
        res["att_target_pass_columns"] = ["blank_with_delimiters", "own_image_with_delimiters", "first_token"]
    if "pair" in arms:
        h3, ht, ho = Hs["T3_clean"], Hs["T3_twin"], Hs["T3_other"]
        res["pair"] = {
            "leak_other_minus_twin": metrics.boot(lambda u, v: np.mean(u - v), ho, ht),
            "same_minus_twin": metrics.boot(lambda u, v: np.mean(u - v), Hs["T3_same"], ht),
            "loss_clean_minus_other": metrics.boot(lambda u, v: np.mean(u - v), h3, ho),
            "loss_clean_minus_twin": metrics.boot(lambda u, v: np.mean(u - v), h3, ht),
            "recovery_twin": {c: metrics.boot(rho, Hs[f"T3_twin_{c}"], ht, h3)
                              for c in ("R1", "R2", "R5", "R6", "R1R6", "iso", "F2", "F1_l8")},
            "recovery_other": {c: metrics.boot(rho, Hs[f"T3_other_{c}"], ho, h3) for c in ("R1", "R6", "R1R6")},
        }
    if "recall" in arms:
        hf = Hs["T4_other"]
        res["recall"] = {
            "ratio_rewind_other": metrics.boot(ratio, Hs["T4_other_rw"], hf),
            "ratio_rewind_twin": metrics.boot(ratio, Hs["T4_twin_rw"], Hs["T4_twin"]),
            "cost_of_second_image": metrics.boot(lambda u, v: np.mean(u - v), Hs["T4_alone"], hf),
            "replacement_acc": {c: float(np.mean(v)) for c, v in REP4.items()},
        }

    # ---------------- decisions (rules pre-registered in experiments/E007-confirm/README.md) ----------------
    dec = {}
    if a.tier == "gate":
        h3, ht, ho = Hs["T3_clean"], Hs["T3_twin"], Hs["T3_other"]
        mt, mo = res["H_mean_ci"]["T3_twin"], res["H_mean_ci"]["T3_other"]
        rt = res["pair"]["recovery_twin"]
        r16, r1, r6 = rt["R1R6"], rt["R1"], rt["R6"]
        dec["gate/G7_valid"] = valid
        dec["gate/G7_c1"] = bool(mt[0] < 0 and mt[2] < 0)
        dec["gate/G7_c2"] = bool(mo[0] > 0 and mo[1] > 0)
        dec["gate/G7_c3"] = bool(fin(*r16) and r16[0] >= 0.70 and r16[1] >= 0.50)
        dec["gate/G7_c4"] = bool(fin(*r1, *r6) and r1[0] >= 0.10 and r1[1] > 0 and r6[0] >= 0.10 and r6[1] > 0)
        dec["gate/G7_pass"] = all(dec[f"gate/G7_{c}"] for c in ("valid", "c1", "c2", "c3", "c4"))
        lo_, ro1 = res["pair"]["loss_clean_minus_other"], res["pair"]["recovery_other"]["R1"]
        mf, rr, ra = res["H_mean_ci"]["T4_other"], res["recall"]["ratio_rewind_other"], res["recall"]["replacement_acc"]
        dec["gate/G8_valid"] = valid
        dec["gate/G8_c1"] = bool(lo_[1] > 0 and fin(*ro1) and ro1[0] >= 0.50 and ro1[1] > 0.20)
        dec["gate/G8_c2"] = bool(mf[1] > 0 and res["summary"]["T4_other"]["pairing"] >= 0.80)
        dec["gate/G8_c3"] = bool(fin(*rr) and rr[0] >= 0.80 and rr[1] >= 0.70)
        dec["gate/G8_c4"] = bool(ra["T4_other_rw"] >= ra["T4_other"] - 0.05)
        dec["gate/G8_pass"] = all(dec[f"gate/G8_{c}"] for c in ("valid", "c1", "c2", "c3", "c4"))
    elif a.tier == "main":
        dec["main/valid"] = valid
        if "blank" in arms:
            L, r1, r2 = res["loss"], res["recovery"]["R1_state"], res["recovery"]["R2_attn"]
            ra = res["replacement_acc"]
            dec["main/M1"] = bool(L[1] > 0)
            dec["main/M2"] = bool(fin(*r1) and r1[0] >= 0.50 and r1[1] > 0.20)
            dec["main/M3"] = bool(fin(*r2) and r2[2] < 0.25)
            dec["main/M4"] = bool(ra["R1_state"] >= ra["clean"] - 0.02)
        if "pair" in arms:
            mt, rt = res["H_mean_ci"]["T3_twin"], res["pair"]["recovery_twin"]
            r16, r1, r6 = rt["R1R6"], rt["R1"], rt["R6"]
            lo_, ro1 = res["pair"]["loss_clean_minus_other"], res["pair"]["recovery_other"]["R1"]
            dec["main/M5"] = bool(mt[0] < 0 and mt[2] < 0)
            dec["main/M6"] = bool(fin(*r16, *r1, *r6) and r16[0] >= 0.70 and r16[1] >= 0.50 and r1[1] > 0
                                  and r6[1] > 0)
            dec["main/M7"] = bool(lo_[1] > 0 and fin(*ro1) and ro1[0] >= 0.50 and ro1[1] > 0.20)
        if "recall" in arms:
            rr, ra = res["recall"]["ratio_rewind_other"], res["recall"]["replacement_acc"]
            dec["main/M8"] = bool(fin(*rr) and rr[0] >= 0.80 and rr[1] >= 0.70
                                  and ra["T4_other_rw"] >= ra["T4_other"] - 0.02)
    res.update(dec)
    res["scores"] = S
    res["replacement_correct"] = {**{c: v for c, v in REP.items() if v}, **{c: v for c, v in REP4.items() if v}}
    res["wall_s"] = time.time() - t_start
    with open(os.path.join(a.out, "g7_summary.json"), "w") as f:
        json.dump(res, f, indent=1, default=hz.jsonable)
    print("identity", ident, "valid", valid, flush=True)
    if "blank" in arms:
        print("loss", res["loss"], "recovery", {k_: [round(v, 3) for v in vv] for k_, vv in res["recovery"].items()},
              flush=True)
    if "pair" in arms:
        print("pair", {k_: v for k_, v in res["pair"].items()}, flush=True)
    if "recall" in arms:
        print("recall", res["recall"], flush=True)
    print("DECISIONS", dec, flush=True)


if __name__ == "__main__":
    main()
