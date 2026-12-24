"""G4: length-aware logit scaling of the caption's attention queries (experiments/E005-logn-fix/README.md).

Intervention (training-free, SSMax-style): in the 6 gated softmax-attention layers, the queries of every token after
the image prefix (the caption and the answer position) are multiplied by lambda(N) = 1 + s * ln(N / N0), where N is
the number of keys at the end of the prefix and N0 the same count with no blank image. This multiplies those queries'
attention logits by lambda(N) (RoPE and the dot product are linear in q); at N = N0 nothing changes.

Tuning: s from a fixed grid, chosen on dev seeds 2100-2149 by strict accuracy in arm D-before at 1792 px.
Evaluation: dev seeds 2000-2099, arm D-before at 1792 px, s* vs s = 0.
c1 strict gain >= +0.05 (point) and paired-bootstrap CI lower bound >= +0.02
c2 colour-replacement choice change (true caption vs one colour replaced by an absent colour), CI lower bound >= -0.02
"""
import argparse
import contextlib
import copy
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as hz  # noqa: E402
import metrics  # noqa: E402
import scenes  # noqa: E402

GRID = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
PX = 1792


@contextlib.contextmanager
def scale_queries(H, lam):
    hooks = []
    if lam != 1.0:
        for i, t in enumerate(H.layer_types):
            if t == "full_attention":
                hooks.append(H.layers[i].self_attn.q_norm.register_forward_hook(lambda m, a, o: o * lam))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def scene_scores(H, sid, bl, svals, n0):
    """Arm D-before at PX: for each s, 2x2 scores and the two replacement scores (true caption of each image
    vs its replacement caption)."""
    sc = scenes.scene(sid)
    ims = scenes.images(sc)
    caps = [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
    reps = [scenes.replacement(sc, "objs"), scenes.replacement(sc, "swap")]
    out = {s: {"S": [[0.0, 0.0], [0.0, 0.0]], "R": [0.0, 0.0]} for s in svals}
    for x in (0, 1):
        feats = [bl, H.features([ims[x]])[0]]
        imgs = [scenes.blank(PX), ims[x]]
        encs = [H.encode(imgs, hz.T2.format(c=c)) for c in caps + [reps[x]]]
        P = H.image_spans(encs[0])[-1][1] + 1
        cache = H.prefill(encs[0], feats, P)[0]
        lam_n = math.log(P / n0)
        ep = [H.embed(e, feats) for e in encs]
        for s in svals:
            with scale_queries(H, 1.0 + s * lam_n):
                for c in (0, 1):
                    out[s]["S"][x][c] = H.continue_from(copy.deepcopy(cache), *ep[c], P)
                out[s]["R"][x] = H.continue_from(copy.deepcopy(cache), *ep[2], P)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tune", type=int, default=50)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    env = hz.env_info(__file__)
    print("env", env, flush=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    bl = H.features([scenes.blank(PX)])[0]
    sc0 = scenes.scene(scenes.DEV[0])
    e0 = H.encode([scenes.images(sc0)[0]], hz.T2.format(c="x"))
    n0 = H.image_spans(e0)[-1][1] + 1
    tune_ids = scenes.DEV[100: 100 + a.tune]
    eval_ids = scenes.DEV[: a.n]
    res = {"env": env, "model": a.model, "grid": GRID, "px": PX, "N0": n0, "tune_ids": tune_ids,
           "eval_ids": eval_ids}

    tune = {s: [] for s in GRID}
    for k, sid in enumerate(tune_ids):
        o = scene_scores(H, sid, bl, GRID, n0)
        for s in GRID:
            tune[s].append(o[s]["S"])
        if (k + 1) % 10 == 0:
            print(f"tune {k + 1}/{len(tune_ids)}", flush=True)
    res["tune"] = {str(s): metrics.summary(np.array(v)) for s, v in tune.items()}
    s_star = max(GRID, key=lambda s: (res["tune"][str(s)]["strict"], -s))
    res["s_star"] = s_star
    print("tune", {s: res["tune"][str(s)]["strict"] for s in GRID}, "s*", s_star, flush=True)

    ev = {s: {"S": [], "R": []} for s in (0.0, s_star)}
    for k, sid in enumerate(eval_ids):
        o = scene_scores(H, sid, bl, sorted(set([0.0, s_star])), n0)
        for s in ev:
            ev[s]["S"].append(o[s]["S"])
            ev[s]["R"].append(o[s]["R"])
        if (k + 1) % 20 == 0:
            print(f"eval {k + 1}/{len(eval_ids)}", flush=True)
    S0, S1 = np.array(ev[0.0]["S"]), np.array(ev[s_star]["S"])
    st0, st1 = metrics.decisions(S0)["strict"].astype(float), metrics.decisions(S1)["strict"].astype(float)
    rp = lambda S, R: np.stack([S[:, 0, 0] > R[:, 0], S[:, 1, 1] > R[:, 1]], 1).mean(1)  # noqa: E731
    rep0, rep1 = rp(S0, np.array(ev[0.0]["R"])), rp(S1, np.array(ev[s_star]["R"]))
    res["eval"] = {"s0": metrics.summary(S0), "s_star": metrics.summary(S1),
                   "strict_gain": metrics.boot(lambda u, v: np.mean(u - v), st1, st0),
                   "H_gain": metrics.boot(lambda u, v: np.mean(u - v), metrics.contrasts(S1)[0],
                                          metrics.contrasts(S0)[0]),
                   "replacement_s0": float(rep0.mean()), "replacement_s_star": float(rep1.mean()),
                   "replacement_change": metrics.boot(lambda u, v: np.mean(u - v), rep1, rep0)}
    g = res["eval"]
    gate = {"gate/c1": bool(g["strict_gain"][0] >= 0.05 and g["strict_gain"][1] >= 0.02),
            "gate/c2": bool(g["replacement_change"][1] >= -0.02)}
    gate["gate/pass"] = all(gate.values())
    res.update(gate)
    res["scores"] = {str(s): v for s, v in ev.items()}
    res["wall_s"] = time.time() - t_start
    with open(os.path.join(a.out, "g4_summary.json"), "w") as f:
        json.dump(res, f, indent=1, default=hz.jsonable)
    print("GATE", gate, g["strict_gain"], g["replacement_change"], flush=True)


if __name__ == "__main__":
    main()
