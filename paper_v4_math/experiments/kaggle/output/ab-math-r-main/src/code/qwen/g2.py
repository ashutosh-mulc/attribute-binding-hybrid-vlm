"""G2 + G2b: binding dilution with the decoder-side visual-token count (experiments/E003-dilution/README.md).

Arm D (primary): blank images of 448 / 896 / 1792 px (196 / 784 / 3136 extra visual tokens) placed before or after
the 256-px target image; every image is encoded on its own, so the target's visual tokens are identical at every
level (E001 lesson L4). Template T2 at every level. Scores come from prefill (everything up to the last
<|vision_end|>) + caption continuation (route error about 6e-5, E001/E004).
Arm E (secondary, confounded): the 256-px scene centred in a 256 / 512 / 1024 / 1792-px canvas, template T1.

G2  c1 arm D-before: R = mean H(1792) / mean H(0), paired-bootstrap CI upper bound < 0.70 (mean H <= 0 -> R <= 0)
    c2 arm D-before: no step between consecutive levels with a paired increase in mean H whose CI excludes 0
    c3 arm E: point estimate R < 1
G2b c1 DeltaNet state at the caption (state after the last image, fixed random read-out of each head): colour-of-
       named-shape probe (grouped 5-fold CV over scenes, twins together; 0.50 = bag-of-words ceiling); in >= 1
       DeltaNet block, (acc_after - 0.5) / (acc_before - 0.5) < 0.80 at 1792 px with CI upper bound < 1
    c2 behaviour: mean H(after, 1792) < mean H(before, 1792), paired CI of the difference excluding 0
Logged: attention mass from the answer position onto the target's object cells, the target and the blanks per
attention layer and level; log-log slope of mean H vs N (only if all means > 0); measured prod(alpha) over the
extra tokens per DeltaNet layer.
"""
import argparse
import copy
import json
import os
import sys
import time

import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn >= 1.10 renames C; same estimator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import harness as hz  # noqa: E402
import metrics  # noqa: E402
import scenes  # noqa: E402
import synth  # noqa: E402

LEVELS = [0, 448, 896, 1792]
CANVAS = [256, 512, 1024, 1792]
NPROJ = 2  # fixed random read-out queries per DeltaNet head for the state probe


def ratio(h, h0):
    m0 = np.mean(h0)
    return float(np.mean(h) / m0) if m0 > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--arms", default="before,after,E")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    env = hz.env_info(__file__)
    print("env", env, flush=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    ids = scenes.DEV[: a.n]
    arms = a.arms.split(",")
    na = [i for i, t in enumerate(H.layer_types) if t == "full_attention"]
    ng = [i for i, t in enumerate(H.layer_types) if t == "linear_attention"]
    blocks, prev = [], -1
    for i in na:
        blocks.append([g for g in ng if prev < g < i])
        prev = i
    m0 = H.layers[ng[0]].linear_attn
    g = torch.Generator().manual_seed(2027)
    Q = torch.randn(m0.num_v_heads, m0.head_k_dim, NPROJ, generator=g)
    Q = (Q / Q.norm(dim=1, keepdim=True)).to(H.device)
    bl_feats = {px: H.features([scenes.blank(px)])[0] for px in LEVELS if px}
    ntok = {px: (int(bl_feats[px].shape[0]) if px else 0) for px in LEVELS}
    res = {"env": env, "model": a.model, "dtype": a.dtype, "scene_ids": ids, "levels_px": LEVELS,
           "extra_tokens": ntok, "canvas_px": CANVAS, "arms": arms, "gdn_blocks": blocks}
    conds = [("before", px) for px in LEVELS] + [("after", px) for px in LEVELS if px]
    conds = [c for c in conds if c[0] in arms or (c[1] == 0 and "after" in arms)]
    S = {f"{arm}_{px}": [] for arm, px in conds}
    if "E" in arms:
        S.update({f"E_{cv}": [] for cv in CANVAS})
    mass = {f"{arm}_{px}": {i: [] for i in na} for arm, px in conds}
    state_conds = [c for c in (("before", 0), ("before", 1792), ("after", 1792)) if c in conds]
    ST = {f"{arm}_{px}": np.zeros((len(ids), 2, len(ng), m0.num_v_heads * NPROJ * m0.head_v_dim), np.float16)
          for arm, px in state_conds}
    logalpha = {f"after_{px}": [] for px in LEVELS if px and ("after", px) in conds}
    t0 = time.time()
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
        tf = [H.features([im])[0] for im in ims]
        union = sorted(set(sum([m["tokens"] for m in scenes.token_masks(sc)], [])))
        for arm, px in conds:
            key = f"{arm}_{px}"
            m = [[0.0, 0.0], [0.0, 0.0]]
            for x in (0, 1):
                if px == 0:
                    imgs, feats, ti = [ims[x]], [tf[x]], 0
                elif arm == "before":
                    imgs, feats, ti = [scenes.blank(px), ims[x]], [bl_feats[px], tf[x]], 1
                else:
                    imgs, feats, ti = [ims[x], scenes.blank(px)], [tf[x], bl_feats[px]], 0
                encs = [H.encode(imgs, hz.T2.format(c=c)) for c in caps]
                spans = H.image_spans(encs[0])
                P = spans[-1][1] + 1
                want_alpha = key in logalpha and x == 0
                if want_alpha:
                    with H.capture(gdn_gates=True) as rec:
                        cache = H.prefill(encs[0], feats, P)[0]
                    bs, be = spans[1]
                    logalpha[key].append([float(rec["gdn"][i]["alpha"][bs:be].log().sum(0).mean()) for i in ng])
                else:
                    cache = H.prefill(encs[0], feats, P)[0]
                if key in ST:
                    for li, i in enumerate(ng):
                        Sst = H.recurrent_state(cache, i)[0].float()  # (heads, K, V)
                        ST[key][k, x, li] = torch.einsum("hkv,hkm->hmv", Sst, Q).reshape(-1).cpu().numpy()
                st, en = spans[ti]
                for c in (0, 1):
                    emb, pos = H.embed(encs[c], feats)
                    if c == x:  # true pair: log attention mass from the answer position
                        with H.capture(rows=[-1], gdn_gates=False) as rec:
                            m[x][c] = H.continue_from(copy.deepcopy(cache), emb, pos, P)
                        for i in na:
                            w = rec["attn"][i][:, 0]  # (heads, keys)
                            blank_idx = [s for j, s in enumerate(spans) if j != ti]
                            mass[key][i].append([float(w[:, [st + t for t in union]].sum(-1).mean()),
                                                 float(w[:, st:en].sum(-1).mean()),
                                                 float(sum(w[:, s0:s1].sum(-1).mean() for s0, s1 in blank_idx))
                                                 if blank_idx else 0.0])
                    else:
                        m[x][c] = H.continue_from(copy.deepcopy(cache), emb, pos, P)
            S[key].append(m)
        if "E" in arms:
            for cv in CANVAS:
                imsE = scenes.images(sc, cv)
                S[f"E_{cv}"].append([[H.score_plain(H.encode([imsE[x]], hz.T1.format(c=c))) for c in caps]
                                     for x in (0, 1)])
        if (k + 1) % 10 == 0 or k == 0:
            print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["timing_s"] = time.time() - t0
    Hs = {kk: metrics.contrasts(np.array(v))[0] for kk, v in S.items() if v}
    res["summary"] = {kk: metrics.summary(np.array(v)) for kk, v in S.items() if v}
    res["H_mean_ci"] = {kk: metrics.boot(np.mean, h) for kk, h in Hs.items()}
    res["attention_mass"] = {kk: {str(i): np.mean(v[i], 0).tolist() for i in na if v[i]} for kk, v in mass.items()}
    res["attention_mass_columns"] = ["target_object_cells", "target_all", "blanks"]
    res["log_prod_alpha_over_blank"] = {kk: np.mean(v, 0).tolist() for kk, v in logalpha.items() if v}
    gate = {}
    if "before" in arms:
        h0, h3 = Hs["before_0"], Hs["before_1792"]
        R = metrics.boot(ratio, h3, h0)
        res["G2_R_before"] = R
        steps = []
        for p0, p1 in zip(LEVELS[:-1], LEVELS[1:]):
            steps.append(metrics.boot(lambda u, v: np.mean(u - v), Hs[f"before_{p1}"], Hs[f"before_{p0}"]))
        res["G2_steps_before"] = steps
        ns = [ntok[px] + 64 for px in LEVELS]
        mh = [float(np.mean(Hs[f"before_{px}"])) for px in LEVELS]
        res["G2_loglog_slope_before"] = float(np.polyfit(np.log(ns), np.log(mh), 1)[0]) if min(mh) > 0 else None
        gate["gate/G2_c1"] = bool(R[2] < 0.70)
        gate["gate/G2_c2"] = bool(not any(lo > 0 for _, lo, _ in steps))
    if "E" in arms:
        RE = ratio(Hs["E_1792"], Hs["E_256"])
        res["G2_R_E"] = RE
        gate["gate/G2_c3"] = bool(RE < 1)
    if all(k_ in gate for k_ in ("gate/G2_c1", "gate/G2_c2", "gate/G2_c3")):
        gate["gate/G2_pass"] = gate["gate/G2_c1"] and gate["gate/G2_c2"] and gate["gate/G2_c3"]

    # ---------------- G2b ----------------
    if "after" in arms and "before" in arms:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold
        from sklearn.preprocessing import StandardScaler

        def state_probe(key, li):
            """Per-scene correctness (mean over 2 images x 2 objects) of the colour-of-shape probe on states."""
            X, y, sh, grp = [], [], [], []
            for k, sid in enumerate(ids):
                sc = scenes.scene(sid)
                for x, objs in enumerate((sc["objs"], sc["swap"])):
                    for o in objs:
                        X.append(ST[key][k, x, li].astype(np.float32))
                        y.append(synth.CN.index(o[0]))
                        sh.append(synth.SN.index(o[1]))
                        grp.append(k)
            X, y, sh, grp = np.array(X), np.array(y), np.array(sh), np.array(grp)
            corr = np.zeros(len(y))
            for tr, te in GroupKFold(min(5, len(ids))).split(X, y, grp):
                for s in np.unique(sh[te]):
                    trs, tes = tr[sh[tr] == s], te[sh[te] == s]
                    if len(np.unique(y[trs])) < 2:
                        corr[tes] = y[tes] == (y[trs][0] if len(trs) else -1)
                        continue
                    scl = StandardScaler().fit(X[trs])
                    clf = LogisticRegression(C=1.0, max_iter=5000).fit(scl.transform(X[trs]), y[trs])
                    corr[tes] = clf.predict(scl.transform(X[tes])) == y[tes]
            return np.array([corr[grp == k].mean() for k in range(len(ids))])

        acc = {kk: [state_probe(kk, li) for li in range(len(ng))] for kk in ST}
        res["G2b_state_probe_acc"] = {kk: [float(v.mean()) for v in vs] for kk, vs in acc.items()}
        blk = []
        for b, layers in enumerate(blocks):
            lis = [ng.index(i) for i in layers]
            pa = np.mean([acc["after_1792"][li] for li in lis], 0)
            pb = np.mean([acc["before_1792"][li] for li in lis], 0)
            blk.append(metrics.boot(lambda u, v: (np.mean(u) - 0.5) / (np.mean(v) - 0.5)
                                    if np.mean(v) > 0.5 else np.nan, pa, pb))
        res["G2b_block_retention"] = blk
        dH = metrics.boot(lambda u, v: np.mean(u - v), Hs["after_1792"], Hs["before_1792"])
        res["G2b_dH_after_minus_before"] = dH
        gate["gate/G2b_c1"] = bool(any(np.isfinite(p) and p < 0.80 and np.isfinite(hi) and hi < 1
                                       for p, lo, hi in blk))
        gate["gate/G2b_c2"] = bool(dH[2] < 0)
        gate["gate/G2b_pass"] = gate["gate/G2b_c1"] and gate["gate/G2b_c2"]
    res.update(gate)
    res["scores"] = S
    res["wall_s"] = time.time() - t_start
    np.savez_compressed(os.path.join(a.out, "g2_states.npz"), **ST)
    with open(os.path.join(a.out, "g2_summary.json"), "w") as f:
        json.dump(res, f, indent=1, default=hz.jsonable)
    print("GATE", gate, flush=True)


if __name__ == "__main__":
    main()
