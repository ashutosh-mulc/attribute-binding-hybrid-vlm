"""G3: which channel reads the binding (experiments/E004-channel-swap/README.md).

Per dev scene (base 256 px, template T1): run the image prefix of twin A and of twin B (every token up to and
including <|vision_end|>; it does not depend on the caption), then score each caption by continuing from that
cache. All information from the image reaches the caption through the cache: the attention KV of the 6 gated
softmax layers and the recurrent + conv states of the 18 Gated DeltaNet layers. Swapping one channel with the
twin's tells which channel carries the binding.

c1 identity (lesson L1: like with like): mixing a channel from a second prefill of the same image changes the
   continuation score by < 1e-4 relative to the unmixed continuation (same route). The route error against the
   plain forward is logged separately.
c2 for at least one channel (attention, gdn), the strict decision changes on >= 20% of scenes, paired-bootstrap
   CI lower bound >= 10%.
Logged: H under each swap and its ratio to the unswapped H (-1 = full transfer); swap-all vs the twin's own
scores; swaps of single attention layers and of single DeltaNet blocks (the 3 layers before each attention layer).
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as hz  # noqa: E402
import metrics  # noqa: E402
import scenes  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--route-n", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    env = hz.env_info(__file__)
    print("env", env, flush=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    ids = scenes.DEV[: a.n]
    na = [i for i, t in enumerate(H.layer_types) if t == "full_attention"]
    ng = [i for i, t in enumerate(H.layer_types) if t == "linear_attention"]
    # DeltaNet block b = the linear-attention layers between attention layer b-1 and attention layer b
    blocks, prev = [], -1
    for i in na:
        blocks.append([g for g in ng if prev < g < i])
        prev = i
    variants = {"attention": ("attention", None), "gdn": ("gdn", None), "all": ("all", None)}
    for i in na:
        variants[f"attn_L{i}"] = ("attention", [i])
    for b, blk in enumerate(blocks):
        variants[f"gdn_B{b}_L{blk[0]}-{blk[-1]}"] = ("gdn", blk)
    res = {"env": env, "model": a.model, "dtype": a.dtype, "scene_ids": ids, "attention_layers": na,
           "gdn_blocks": blocks, "variants": list(variants)}
    S = {"base": []}
    S.update({v: [] for v in variants})
    ident, route = 0.0, 0.0
    t0 = time.time()
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
        feats = [H.features([im]) for im in ims]
        encs = [[H.encode([im], hz.T1.format(c=c)) for c in caps] for im in ims]
        (st, en), = H.image_spans(encs[0][0])
        P = en + 1
        caches = [H.prefill(encs[x][0], feats[x], P)[0] for x in (0, 1)]
        ep = [[H.embed(encs[x][c], feats[x]) for c in (0, 1)] for x in (0, 1)]

        def run(make):
            return [[H.continue_from(make(x), *ep[x][c], P) for c in (0, 1)] for x in (0, 1)]

        base = run(lambda x: copy.deepcopy(caches[x]))
        S["base"].append(base)
        for v, (ch, layers) in variants.items():
            S[v].append(run(lambda x: H.mix_cache(caches[x], caches[1 - x], ch, layers)))
        # c1: identity with a second prefill of the same image, same route as `base`
        again = [H.prefill(encs[x][0], feats[x], P)[0] for x in (0, 1)]
        for ch in ("attention", "gdn"):
            m = run(lambda x: H.mix_cache(caches[x], again[x], ch))
            ident = max(ident, float(np.abs(np.array(m) - np.array(base)).max()))
        if k < a.route_n:
            plain = [[H.score_plain(encs[x][c]) for c in (0, 1)] for x in (0, 1)]
            route = max(route, float(np.abs(np.array(plain) - np.array(base)).max()))
        if (k + 1) % 20 == 0 or k == 0:
            print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["timing_s"] = time.time() - t0
    res["identity_max_delta"] = ident
    res["route_error_vs_plain_max"] = route

    Sb = np.array(S["base"])
    Hb = metrics.contrasts(Sb)[0]
    strict_b = metrics.decisions(Sb)["strict"]
    res["base"] = metrics.summary(Sb)
    out = {}
    for v in variants:
        Sv = np.array(S[v])
        Hv = metrics.contrasts(Sv)[0]
        flip = (metrics.decisions(Sv)["strict"] != strict_b).astype(float)
        out[v] = {"summary": metrics.summary(Sv), "strict_changed": metrics.boot(np.mean, flip),
                  "pairing_changed": float(np.mean((Hv > 0) != (Hb > 0))),
                  "H_ratio": float(np.mean(Hv) / np.mean(Hb)) if np.mean(Hb) != 0 else None,
                  "H_ratio_ci": metrics.boot(lambda h, hb: np.mean(h) / np.mean(hb), Hv, Hb)}
        print(v, {"strict_changed": out[v]["strict_changed"], "H_ratio": out[v]["H_ratio"]}, flush=True)
    res["swap"] = out
    twin = Sb[:, ::-1, :]  # rows exchanged: the twin's own scores
    res["swap_all_vs_twin_max_delta"] = float(np.abs(np.array(S["all"]) - twin).max())
    res["scores"] = S

    c1 = ident < 1e-4
    c2s = {ch: out[ch]["strict_changed"] for ch in ("attention", "gdn")}
    c2 = any(p >= 0.20 and lo >= 0.10 for p, lo, hi in c2s.values())
    gate = {"gate/c1": bool(c1), "gate/c2": bool(c2)}
    gate["gate/pass"] = all(gate.values())
    res.update(gate)
    res["wall_s"] = time.time() - t_start
    with open(os.path.join(a.out, "g3_summary.json"), "w") as f:
        json.dump(res, f, indent=1, default=hz.jsonable)
    print("GATE", gate, "identity", ident, "route", route, "strict_changed", c2s, flush=True)


if __name__ == "__main__":
    main()
