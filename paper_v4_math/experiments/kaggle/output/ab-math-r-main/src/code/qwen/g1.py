"""G1: premise - binding is present in the visual tokens but not fully read (experiments/E002-premise/README.md).

Probes (colour of a named shape; per-shape logistic regression; trained on scenes of 11 shape pairs, tested on
the 4 held-out pairs; both twins of a scene always in the same split, so a bag-of-words representation scores at
most 0.50), on decoder hidden states at every layer (-1 = decoder input, 0..23 = after each decoder layer):
  obj    equal-weight mean of the two objects' cell means                    -> c1
         (a bag-of-words code, additive in colour and shape per cell, gives the same vector for both twins)
  union  mean over the union of both objects' cells (area-weighted)          (logged; size can leak binding)
  img    mean over all image tokens                                         (logged)
  named  mean over the named shape's own cells                              (logged; local colour)
  read   last input token of 'What color is the <shape>? ...'               (c3, readout route)

c1 present: max over layers of the obj probe's held-out accuracy >= 0.90
c2 recognition: colour-replacement choice (T1, base regime) >= 0.90 (2 decisions per scene)
c3 not fully read, in >= 1 regime (base 256 px; 1024-px canvas; 3-object one-cue distractor):
   strict <= 0.80, or mean H <= mean max(|A|,|B|); or (base) max-layer read probe <= max-layer obj probe - 0.10
Logged: BoW control probe, colour-QA accuracy (2 present colours / all 6), paired-bootstrap CIs, and (lesson L2)
how much joint vs per-image encoding moves s and H with a blank 1792-px image before the target.
"""
import argparse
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

QA = "What color is the {s}? Answer with one word."
POOLS = ("obj", "union", "img", "named", "read")


def quad(H, imA, imB, cA, cB, tmpl=hz.T1):
    s = lambda im, c: H.score_plain(H.encode([im], tmpl.format(c=c)))  # noqa: E731
    return [[s(imA, cA), s(imA, cB)], [s(imB, cA), s(imB, cB)]]


def regime_summary(S):
    S = np.asarray(S, dtype=np.float64)
    Hc, A, B = metrics.contrasts(S)
    abm = np.maximum(np.abs(A), np.abs(B))
    dec = metrics.decisions(S)
    out = metrics.summary(S)
    out["ci"] = {"strict": metrics.boot(np.mean, dec["strict"].astype(float)),
                 "choice": metrics.boot(np.mean, dec["choice"].astype(float)),
                 "pairing": metrics.boot(np.mean, dec["pairing"].astype(float)),
                 "H_mean": metrics.boot(np.mean, Hc), "AB_max_mean": metrics.boot(np.mean, abm),
                 "H_minus_ABmax": metrics.boot(np.mean, Hc - abm)}
    return out


def probe(X, shape_of, colour_of, test_mask, C=1.0):
    """Per-shape colour probe. Returns correctness of every test example (others False) or None if no test."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    correct = np.zeros(len(X), bool)
    if not test_mask.any():
        return None
    for s in range(len(synth.SN)):
        tr = (shape_of == s) & ~test_mask
        te = (shape_of == s) & test_mask
        if not te.any():
            continue
        if not tr.any():
            continue
        ys = colour_of[tr]
        if len(np.unique(ys)) < 2:
            pred = np.full(te.sum(), ys[0])
        else:
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(X[tr]), ys)
            pred = clf.predict(sc.transform(X[te]))
        correct[te] = pred == colour_of[te]
    return correct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--path-n", type=int, default=20)
    ap.add_argument("--regimes", default="base,canvas1024,distractor")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    env = hz.env_info(__file__)
    print("env", env, flush=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    ids = scenes.DEV[: a.n]
    regimes = a.regimes.split(",")
    res = {"env": env, "model": a.model, "dtype": a.dtype, "scene_ids": ids, "regimes": regimes, "qa": QA}
    tok = H.proc.tokenizer
    # first token of "Red"/"red" etc.; a colour's QA logit = logsumexp over its two case variants
    col_ids = [[tok.encode(v, add_special_tokens=False)[0] for v in (c.capitalize(), c)] for c in synth.CN]
    flat = [t for v in col_ids for t in v]
    assert len(set(flat)) == len(flat), col_ids
    col_ids = torch.tensor(col_ids)
    res["colour_token_ids"] = col_ids.tolist()
    nL = len(H.layer_types) + 1  # decoder input + 24 layers
    layer_keys = list(range(-1, len(H.layer_types)))

    # ---------------- base regime: scores, replacement, captures ----------------
    S, rep = {r: [] for r in regimes}, []
    n_img = 2 * len(ids)
    d = H.model.config.text_config.hidden_size
    F = {p: np.zeros((n_img, 2, nL, d), np.float16) for p in POOLS}  # [image, object j, layer, d]
    qa_logits = np.zeros((n_img, 2, len(synth.CN)), np.float32)
    shape_of = np.zeros((n_img, 2), int)
    colour_of = np.zeros((n_img, 2), int)
    scene_of = np.zeros((n_img, 2), int)
    prefix_check = 0.0
    t0 = time.time()
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        imA, imB = scenes.images(sc)
        cA, cB = scenes.caption(sc["objs"]), scenes.caption(sc["swap"])
        if "base" in regimes:
            q = quad(H, imA, imB, cA, cB)
            S["base"].append(q)
            sA = H.score_plain(H.encode([imA], hz.T1.format(c=scenes.replacement(sc, "objs"))))
            sB = H.score_plain(H.encode([imB], hz.T1.format(c=scenes.replacement(sc, "swap"))))
            rep.append([q[0][0] > sA, q[1][1] > sB])
        masks = scenes.token_masks(sc)
        union = sorted(set(masks[0]["tokens"]) | set(masks[1]["tokens"]))
        for x, (im, key) in enumerate(((imA, "objs"), (imB, "swap"))):
            i = 2 * k + x
            first = None
            for j, o in enumerate(sc[key]):
                enc = H.encode([im], QA.format(s=o[1]))
                L = enc["input_ids"].shape[1]
                (st, en), = H.image_spans(enc)
                sets = {"o0": [st + t for t in masks[0]["tokens"]], "o1": [st + t for t in masks[1]["tokens"]],
                        "union": [st + t for t in union], "img": list(range(st, en))}
                with H.capture(hidden_rows=[L - 1], hidden_means=sets, gdn_gates=False) as rec:
                    lg = H.last_logits(enc)
                qa_logits[i, j] = torch.logsumexp(lg[col_ids], 1).numpy()
                hm = {p: torch.stack([rec["hmean"][p][li] for li in layer_keys]) for p in sets}
                F["obj"][i, j] = ((hm["o0"] + hm["o1"]) / 2).numpy()
                F["union"][i, j] = hm["union"].numpy()
                F["img"][i, j] = hm["img"].numpy()
                F["named"][i, j] = hm[f"o{j}"].numpy()
                F["read"][i, j] = torch.stack([rec["hid"][li][0] for li in layer_keys]).numpy()
                shape_of[i, j] = synth.SN.index(o[1])
                colour_of[i, j] = synth.CN.index(o[0])
                scene_of[i, j] = sid
                # image-token states cannot depend on the question that follows (causal): check it (L1)
                if first is None:
                    first = torch.stack([rec["hmean"]["img"][li] for li in layer_keys])
                else:
                    prefix_check = max(prefix_check, float((torch.stack(
                        [rec["hmean"]["img"][li] for li in layer_keys]) - first).abs().max()))
        if "canvas1024" in regimes:
            S["canvas1024"].append(quad(H, *scenes.images(sc, 1024), cA, cB))
        if "distractor" in regimes:
            sd = scenes.scene(sid, distractor=True)
            S["distractor"].append(quad(H, *scenes.images(sd), cA, cB))
        if (k + 1) % 25 == 0 or k == 0:
            print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["timing_s"] = time.time() - t0
    res["prefix_independence_max_delta"] = prefix_check

    # ---------------- probes ----------------
    held = np.array([scenes.shape_pair(scenes.scene(int(s))) in scenes.HELDOUT_PAIRS
                     for s in scene_of[:, 0]])
    test_mask = np.repeat(held[:, None], 2, 1).reshape(-1)
    sh, co, so = shape_of.reshape(-1), colour_of.reshape(-1), scene_of.reshape(-1)
    res["probe_n_test_examples"] = int(test_mask.sum())
    res["probe_n_test_scenes"] = int(len(np.unique(so[test_mask])))
    acc = {p: [] for p in POOLS}
    acc_ci = {p: [] for p in POOLS}

    def per_scene(correct):
        u = np.unique(so[test_mask])
        return np.array([correct[test_mask & (so == s)].mean() for s in u])

    for p in POOLS:
        for li in range(nL):
            X = F[p][:, :, li].reshape(len(sh), -1).astype(np.float32)
            c = probe(X, sh, co, test_mask)
            if c is None:
                acc[p].append(float("nan"))
                acc_ci[p].append(None)
                continue
            acc[p].append(float(c[test_mask].mean()))
            acc_ci[p].append(metrics.boot(np.mean, per_scene(c)))
    bow = np.zeros((len(sh), 12), np.float32)
    for i in range(n_img):
        for j in range(2):
            for jj in range(2):
                bow[2 * i + j, colour_of[i, jj]] = 1
                bow[2 * i + j, 6 + shape_of[i, jj]] = 1
    cb = probe(bow, sh, co, test_mask)
    res["probe_bow"] = None if cb is None else float(cb[test_mask].mean())
    res["probe_acc"] = {p: dict(zip([str(li) for li in layer_keys], acc[p])) for p in POOLS}
    res["probe_ci"] = {p: dict(zip([str(li) for li in layer_keys], acc_ci[p])) for p in POOLS}
    best = {p: (float(np.nanmax(acc[p])), layer_keys[int(np.nanargmax(acc[p]))])
            if np.isfinite(acc[p]).any() else (float("nan"), None) for p in POOLS}
    res["probe_best"] = best
    print("probe best", best, "bow", res["probe_bow"], flush=True)

    # colour QA (behavioural read; 2 present colours -> BoW ceiling 0.50)
    ql = qa_logits.reshape(-1, len(synth.CN))
    pred6 = ql.argmax(1)
    pres = np.zeros_like(ql, bool)
    for i in range(n_img):
        for j in range(2):
            pres[2 * i + j, colour_of[i]] = True
    pred2 = np.where(pres, ql, -np.inf).argmax(1)
    scene_rows = so.reshape(-1, 4)[:, 0]
    qa2 = (pred2 == co).reshape(-1, 4).mean(1)
    qa6 = (pred6 == co).reshape(-1, 4).mean(1)
    res["qa_acc_2"] = metrics.boot(np.mean, qa2)
    res["qa_acc_6"] = metrics.boot(np.mean, qa6)
    res["qa_acc_2_heldout_scenes"] = float(qa2[np.isin(scene_rows, np.unique(so[test_mask]))].mean()) \
        if test_mask.any() else None
    print("qa", res["qa_acc_2"], res["qa_acc_6"], flush=True)

    # ---------------- regimes ----------------
    res["regime"] = {r: regime_summary(S[r]) for r in regimes if S[r]}
    res["scores"] = S
    if rep:
        res["replacement"] = metrics.boot(np.mean, np.array(rep, float).mean(1))
    for r, v in res["regime"].items():
        print("regime", r, {kk: v[kk] for kk in ("pairing", "choice", "strict", "H_mean", "AB_max_mean")},
              flush=True)

    # ---------------- L2: encoding-path sensitivity in the arm-D setting ----------------
    if a.path_n:
        blank = scenes.blank(1792)
        fbl = H.features([blank])[0]
        Sp, Sj, rep_floor = [], [], 0.0
        for sid in ids[: a.path_n]:
            sc = scenes.scene(sid)
            imA, imB = scenes.images(sc)
            cA, cB = scenes.caption(sc["objs"]), scenes.caption(sc["swap"])
            mp, mj = [[0, 0], [0, 0]], [[0, 0], [0, 0]]
            for x, im in enumerate((imA, imB)):
                ft = H.features([im])[0]
                for c, cap in enumerate((cA, cB)):
                    enc = H.encode([blank, im], hz.T2.format(c=cap))
                    mp[x][c] = H.score_feats(enc, [fbl, ft])
                    rep_floor = max(rep_floor, abs(H.score_feats(enc, [fbl, ft]) - mp[x][c]))
                    mj[x][c] = H.score_plain(enc)
            Sp.append(mp)
            Sj.append(mj)
        Sp, Sj = np.array(Sp), np.array(Sj)
        Hp, Hj = metrics.contrasts(Sp)[0], metrics.contrasts(Sj)[0]
        res["path_sensitivity"] = {
            "n": int(len(Sp)), "repeat_floor_s": rep_floor,
            "max_abs_ds": float(np.abs(Sp - Sj).max()), "max_abs_dH": float(np.abs(Hp - Hj).max()),
            "max_rel_dH": float((np.abs(Hp - Hj) / np.maximum(np.abs(Hp), 1e-9)).max()),
            "strict_decisions_changed": int((metrics.decisions(Sp)["strict"] != metrics.decisions(Sj)["strict"]).sum())}
        print("path", res["path_sensitivity"], flush=True)

    # ---------------- gate ----------------
    c1 = best["obj"][0] >= 0.90 if np.isfinite(best["obj"][0]) else False
    c2 = res.get("replacement", [0])[0] >= 0.90
    why = []
    for r, v in res["regime"].items():
        if v["strict"] <= 0.80:
            why.append(f"{r}: strict {v['strict']:.3f} <= 0.80")
        if v["H_mean"] <= v["AB_max_mean"]:
            why.append(f"{r}: mean H {v['H_mean']:.2f} <= mean max(|A|,|B|) {v['AB_max_mean']:.2f}")
    if np.isfinite(best["read"][0]) and np.isfinite(best["obj"][0]) and best["read"][0] <= best["obj"][0] - 0.10:
        why.append(f"base: read probe {best['read'][0]:.3f} <= obj probe {best['obj'][0]:.3f} - 0.10")
    res["c3_reasons"] = why
    gate = {"gate/c1": bool(c1), "gate/c2": bool(c2), "gate/c3": bool(why)}
    gate["gate/pass"] = all(gate.values())
    res.update(gate)
    res["wall_s"] = time.time() - t_start
    # obj / union / img pools do not depend on the named object (same image prefix): store them once per image
    np.savez_compressed(os.path.join(a.out, "g1_features.npz"), shape_of=shape_of, colour_of=colour_of,
                        scene_of=scene_of, qa_logits=qa_logits, layers=np.array(layer_keys),
                        F_obj=F["obj"][:, 0], F_union=F["union"][:, 0], F_img=F["img"][:, 0],
                        F_named=F["named"], F_read=F["read"])
    with open(os.path.join(a.out, "g1_summary.json"), "w") as f:
        json.dump(res, f, indent=1, default=hz.jsonable)
    print("GATE", gate, why, flush=True)


if __name__ == "__main__":
    main()
