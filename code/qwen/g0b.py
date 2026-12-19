"""G0b: Qwen3.5 harness gate (experiments/E001-harness/README.md). Runs on a Kaggle GPU.

c1 exact paths: plain HF forward == per-image-feature forward == hooked forward == prefill + continuation
   (max |delta yes-no logit| < 1e-4)
c2 colour-replacement choice >= 0.90 (dev 20 scenes x 2 images = 40 decisions, template T1)
c3 every channel readable: attention probabilities (6 layers, rows sum to 1), GDN alpha/beta/gate/output (18 layers),
   GDN recurrent + conv state and attention KV from the cache; all finite
c4 post-merge token counts as expected for 256/512/1024/1792 canvases and 448/896/1792 blank images; the merged
   tokens whose patch embeddings change when objects are drawn are exactly the cells with object pixels (20/20)
c5 throughput (logged; passes if a base quadruple scores in < 5 s)
c6 target-image tokens identical (max |delta| < 1e-5) whether it is encoded alone or with a blank 1792 image
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as hz  # noqa: E402
import metrics  # noqa: E402
import scenes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    import transformers
    env = {"python": platform.python_version(), "torch": torch.__version__,
           "transformers": transformers.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "revision": open(os.path.join(os.path.dirname(__file__), "..", "..", "REVISION")).read().strip()
           if os.path.exists(os.path.join(os.path.dirname(__file__), "..", "..", "REVISION")) else None}
    try:
        import fla  # noqa: F401
        env["fla"] = True
    except Exception:
        env["fla"] = False
    print("env", env, flush=True)

    H = hz.Harness(a.model, a.dtype, a.device)
    print("layer types:", H.layer_types.count("linear_attention"), "GDN,",
          H.layer_types.count("full_attention"), "attention", flush=True)
    ids = scenes.DEV[: a.n]
    res = {"env": env, "model": a.model, "dtype": a.dtype, "device": a.device, "scene_ids": ids}

    # ---------- c2: scores on the base quadruples + replacement ----------
    S = {t: [] for t in ("T1", "T2")}
    R = {t: [] for t in ("T1", "T2")}
    t0 = time.time()
    for sid in ids:
        sc = scenes.scene(sid)
        imA, imB = scenes.images(sc)
        cA, cB = scenes.caption(sc["objs"]), scenes.caption(sc["swap"])
        rA, rB = scenes.replacement(sc, "objs"), scenes.replacement(sc, "swap")
        for tn, tmpl in (("T1", hz.T1), ("T2", hz.T2)):
            sc_ = lambda im, c: H.score_plain(H.encode([im], tmpl.format(c=c)))  # noqa: E731
            m = [[sc_(imA, cA), sc_(imA, cB)], [sc_(imB, cA), sc_(imB, cB)]]
            S[tn].append(m)
            R[tn].append([m[0][0] > sc_(imA, rA), m[1][1] > sc_(imB, rB)])
    t_quads = (time.time() - t0) / (len(ids) * 2)
    for tn in S:
        res[f"quad_{tn}"] = metrics.summary(np.array(S[tn]))
        res[f"replacement_{tn}"] = float(np.mean(R[tn]))
    res["scores_T1"] = S["T1"]
    c2 = res["replacement_T1"]
    print("c2 replacement T1", c2, "T2", res["replacement_T2"], "| quad T1", res["quad_T1"], flush=True)

    # ---------- c1: exact paths ----------
    deltas = {"feats": [], "hooked": [], "cache": [], "joint_feats": []}
    for sid in ids[:5]:
        sc = scenes.scene(sid)
        imA, _ = scenes.images(sc)
        enc = H.encode([imA], hz.T1.format(c=scenes.caption(sc["objs"])))
        s0 = H.score_plain(enc)
        feats = H.features([imA])
        deltas["feats"].append(abs(H.score_feats(enc, feats) - s0))
        L = enc["input_ids"].shape[1]
        with H.capture(rows=[L - 1], hidden_rows=[L - 1]):
            deltas["hooked"].append(abs(H.score_plain(enc) - s0))
        (st, en), = H.image_spans(enc)
        P = en + 1  # prefix = everything up to and including <|vision_end|>
        cache, emb, pos = H.prefill(enc, feats, P)
        deltas["cache"].append(abs(H.continue_from(cache, emb, pos, P) - s0))
        fj = H.features_joint(enc)[0]
        deltas["joint_feats"].append(float((fj - feats[0]).abs().max()))
    res["c1_deltas"] = {k: float(np.max(v)) for k, v in deltas.items()}
    c1 = max(res["c1_deltas"][k] for k in ("feats", "hooked", "cache"))
    print("c1", res["c1_deltas"], flush=True)

    # ---------- c3: channels readable ----------
    sc = scenes.scene(ids[0])
    imA, imB = scenes.images(sc)
    enc = H.encode([imA], hz.T1.format(c=scenes.caption(sc["objs"])))
    L = enc["input_ids"].shape[1]
    (st, en), = H.image_spans(enc)
    obj_tok = sorted(set(sum([m["tokens"] for m in scenes.token_masks(sc)], [])))
    with H.capture(rows=[L - 1], hidden_rows=[L - 1],
                   hidden_means={"objects": [st + t for t in obj_tok]}) as rec:
        H.score_plain(enc)
    chk = {}
    na = [i for i, t in enumerate(H.layer_types) if t == "full_attention"]
    ng = [i for i, t in enumerate(H.layer_types) if t == "linear_attention"]
    chk["attn_layers"] = sum(rec["attn"].get(i) is not None for i in na)
    chk["attn_rowsum_err"] = max(float((rec["attn"][i].sum(-1) - 1).abs().max()) for i in na
                                 if rec["attn"].get(i) is not None) if chk["attn_layers"] else None
    chk["attn_mass_on_image"] = {i: float(rec["attn"][i][:, 0, st:en].sum(-1).mean()) for i in na
                                 if rec["attn"].get(i) is not None}
    g_ok = 0
    for i in ng:
        d = rec["gdn"].get(i, {})
        if all(k in d for k in ("alpha", "beta", "raw", "gate", "out")) and all(
                torch.isfinite(d[k]).all() for k in ("alpha", "beta", "raw", "gate", "out")):
            g_ok += 1
    chk["gdn_layers"] = g_ok
    chk["alpha_range"] = [float(min(rec["gdn"][i]["alpha"].min() for i in ng)),
                          float(max(rec["gdn"][i]["alpha"].max() for i in ng))]
    chk["alpha_mean_over_image"] = {i: float(rec["gdn"][i]["alpha"][st:en].mean()) for i in ng}
    chk["log_prod_alpha_over_image"] = {i: float(rec["gdn"][i]["alpha"][st:en].log().sum(0).mean()) for i in ng}
    chk["beta_range"] = [float(min(rec["gdn"][i]["beta"].min() for i in ng)),
                         float(max(rec["gdn"][i]["beta"].max() for i in ng))]
    chk["hidden_layers"] = sum(k >= 0 for k in rec["hid"])  # -1 = decoder input (added after G0b)
    chk["hmean_layers"] = sum(k >= 0 for k in rec["hmean"]["objects"])
    feats = H.features([imA])
    cache, emb, pos = H.prefill(enc, feats, en + 1)
    rs = [H.recurrent_state(cache, i) for i in ng]
    cs = [H.conv_state(cache, i) for i in ng]
    chk["recurrent_states"] = sum(r is not None and bool(torch.isfinite(r).all()) for r in rs)
    chk["recurrent_shape"] = list(rs[0].shape) if rs[0] is not None else None
    chk["conv_states"] = sum(c is not None for c in cs)
    chk["kv_layers"] = sum(getattr(cache.layers[i], "keys", None) is not None for i in na)
    # cache-mix identity (G3 c1 preview): swap channels between two caches of the same image
    cache2, _, _ = H.prefill(enc, feats, en + 1)
    s_ref = H.score_plain(enc)
    mix_d = []
    for ch in ("attention", "gdn"):
        mixed = H.mix_cache(cache, cache2, ch)
        mix_d.append(abs(H.continue_from(mixed, emb, pos, en + 1) - s_ref))
    chk["mix_identity_delta"] = float(max(mix_d))
    # does mixing with the twin's cache change the score at all? (logged, G3 decides)
    encB = H.encode([imB], hz.T1.format(c=scenes.caption(sc["objs"])))
    featsB = H.features([imB])
    cacheB, embB, posB = H.prefill(encB, featsB, en + 1)
    chk["twin_swap_scores"] = {
        "A": s_ref, "B": H.score_plain(encB),
        "A_with_B_attention": H.continue_from(H.mix_cache(cache, cacheB, "attention"), emb, pos, en + 1),
        "A_with_B_gdn": H.continue_from(H.mix_cache(cache, cacheB, "gdn"), emb, pos, en + 1)}
    res["c3"] = chk
    c3 = (chk["attn_layers"] == len(na) and chk["attn_rowsum_err"] < 1e-4 and chk["gdn_layers"] == len(ng)
          and chk["recurrent_states"] == len(ng) and chk["conv_states"] == len(ng) and chk["kv_layers"] == len(na)
          and chk["hidden_layers"] == len(H.layer_types) and chk["mix_identity_delta"] < 1e-4)
    print("c3", json.dumps(chk, default=str)[:2000], flush=True)

    # ---------- c4: token counts and object-token positions ----------
    counts = {}
    for cv in (256, 512, 1024, 1792):
        n, g = H.n_tokens(scenes.blank(cv))
        counts[f"canvas_{cv}"] = {"n": n, "grid": g, "expected": (cv // 32) ** 2}
    for cv in (448, 896, 1792):
        n, g = H.n_tokens(scenes.blank(cv))
        counts[f"blank_{cv}"] = {"n": n, "grid": g, "expected": (cv // 32) ** 2}
    counts_ok = all(v["n"] == v["expected"] for v in counts.values())
    # token positions: patch embeddings are local, so a merged token changes iff its 32x32 cell has object pixels
    fb = H.features([scenes.blank(256)])[0]
    pb = H.patch_embeds(scenes.blank(256))
    exact, hits, ious = 0, 0, []
    for sid in ids:
        sc = scenes.scene(sid)
        imA, _ = scenes.images(sc)
        pc = (H.patch_embeds(imA) - pb).norm(dim=-1).amax(-1).cpu().numpy()
        cells = set(np.nonzero(np.sum([m["cover"] for m in scenes.token_masks(sc)], 0) > 0)[0].tolist())
        exact += int(set(np.nonzero(pc > 1e-6)[0].tolist()) == cells)
        # logged: after the vision encoder the change spreads (attention mixes tokens)
        f = H.features([imA])[0]
        ch = (f - fb).norm(dim=-1).cpu().numpy()
        obj = sorted(set(sum([m["tokens"] for m in scenes.token_masks(sc)], [])))
        hits += int(int(np.argmax(ch)) in obj)
        top = set(np.argsort(-ch)[: len(obj)].tolist())
        ious.append(len(top & set(obj)) / len(top | set(obj)))
    res["c4"] = {"counts": counts, "patch_exact": exact, "n": len(ids),
                 "logged_output_argmax_hits": hits, "logged_output_topk_iou_mean": float(np.mean(ious))}
    c4 = counts_ok and exact == len(ids)
    print("c4", res["c4"], flush=True)

    # ---------- c6: target tokens independent of an extra blank image ----------
    sc = scenes.scene(ids[0])
    imA, _ = scenes.images(sc)
    fa = H.features([imA])[0]
    c6d = {}
    for where in ("before", "after"):
        imgs = [scenes.blank(1792), imA] if where == "before" else [imA, scenes.blank(1792)]
        enc = H.encode(imgs, hz.T2.format(c=scenes.caption(sc["objs"])))
        fj = H.features_joint(enc)
        tgt = fj[1] if where == "before" else fj[0]
        c6d[where] = float((tgt - fa).abs().max())
    res["c6"] = c6d
    c6 = max(c6d.values()) < 1e-5
    print("c6", c6d, flush=True)

    # ---------- c5: throughput ----------
    sc = scenes.scene(ids[0])
    imA, _ = scenes.images(sc)
    cap = scenes.caption(sc["objs"])
    enc0 = H.encode([imA], hz.T1.format(c=cap))
    fbl = H.features([scenes.blank(1792)])[0]
    encD = H.encode([scenes.blank(1792), imA], hz.T2.format(c=cap))
    encE = H.encode([scenes.render(sc["objs"], 1792)], hz.T1.format(c=cap))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    thr = {"s_per_quadruple_base_measured": 4 * t_quads / 3,  # loop above ran 3 captions per image per template
           "s_forward_base": hz.timed(H.score_plain, enc0),
           "s_forward_armD_1792_before_cached_blank": hz.timed(
               H.score_feats, encD, [fbl, H.features([imA])[0]]),
           "s_forward_armE_1792_canvas": hz.timed(H.score_plain, encE)}
    with H.capture(rows=[encD["input_ids"].shape[1] - 1]):
        thr["s_forward_armD_1792_captured"] = hz.timed(H.score_feats, encD, [fbl, H.features([imA])[0]], reps=1)
    thr["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    thr["seq_len_armD_1792"] = int(encD["input_ids"].shape[1])
    res["c5"] = thr
    c5 = thr["s_forward_base"] * 4 < 5
    print("c5", thr, flush=True)

    gate = {"gate/c1": bool(c1 < 1e-4), "gate/c2": bool(c2 >= 0.90), "gate/c3": bool(c3), "gate/c4": bool(c4),
            "gate/c5": bool(c5), "gate/c6": bool(c6)}
    gate["gate/pass"] = all(gate.values())
    res.update(gate)
    res["wall_s"] = time.time() - t_start
    with open(os.path.join(a.out, "g0b_summary.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("GATE", gate, flush=True)


if __name__ == "__main__":
    main()
