"""T3 (math paper): the gated delta rule in the real model.
Pre-registration: paper_v4_math/experiments/README.md (T3 and the 12:30 addendum). Theory: BindingTheory/DeltaRule.lean.

Each image is encoded alone. The chat prefix [0, 3) is run, then the image block [3, 69) with a recorder around
transformers' `torch_chunk_gated_delta_rule` (the function the DeltaNet forward calls as a module global), which
keeps each layer's kernel inputs (q, k, v, g, beta) and its initial and final recurrent states.

Layouts. transformers keeps a head's state as S (d_k x d_v) and updates it as S <- (I - b k k^T) a S + b k v^T; the
paper's state is its transpose. The transfer over a block is Phi = M_n ... M_1, M_t = a_t (I - b_t k_t k_t^T), and
S_end = Phi S_init + W (W does not depend on S_init).
"""
import argparse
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
from g10 import C0, WORD, encode  # noqa: E402

EARLY, LATE = (0, 1, 2, 4, 5, 6), (16, 17, 18, 20, 21, 22)


class Recorder:
    def __init__(self):
        self.chunk, self.rec = mq.torch_chunk_gated_delta_rule, mq.torch_recurrent_gated_delta_rule
        self.on, self.calls, self.n_recurrent = False, [], 0
        mq.torch_chunk_gated_delta_rule, mq.torch_recurrent_gated_delta_rule = self._chunk, self._rec

    def _chunk(self, query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
               use_qk_l2norm_in_kernel=False, **kw):
        out = self.chunk(query, key, value, g=g, beta=beta, chunk_size=chunk_size, initial_state=initial_state,
                         output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
        if self.on:
            c = lambda t: None if t is None else t.detach().float().cpu().clone()  # noqa: E731
            self.calls.append({"q": c(query)[0], "k": c(key)[0], "v": c(value)[0], "g": c(g)[0], "beta": c(beta)[0],
                               "init": c(initial_state)[0], "final": c(out[1])[0], "l2": use_qk_l2norm_in_kernel,
                               "chunk": chunk_size, "raw": (query, key, value, g, beta, kw)})
        return out

    def _rec(self, *a, **k):
        if self.on:
            self.n_recurrent += 1
        return self.rec(*a, **k)


def l2n(x):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)  # the kernel's l2norm, eps 1e-6


def recurrence(init, k, v, g, beta):
    """float64 delta rule, transformers layout. init (h, dk, dv); k (n, h, dk) normalised; v (n, h, dv); g, beta (n, h)."""
    S = init.astype(np.float64).copy()
    for t in range(k.shape[0]):
        S *= np.exp(g[t])[:, None, None]
        kv = np.einsum("hkv,hk->hv", S, k[t])
        S += k[t][:, :, None] * (beta[t][:, None] * (v[t] - kv))[:, None, :]
    return S


def transfer(k, g, beta):
    """Phi = M_n ... M_1 per head, float64; k (n, h, dk) normalised."""
    n, h, d = k.shape
    Phi = np.broadcast_to(np.eye(d), (h, d, d)).copy()
    for t in range(n):
        kt = k[t]  # (h, d)
        Phi = np.exp(g[t])[:, None, None] * (Phi - beta[t][:, None, None] * kt[:, :, None] * np.einsum("hk,hkj->hj", kt, Phi)[:, None, :])
    return Phi


def erank(M):
    s = np.linalg.svd(M, compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--start", type=int, default=100)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--smoke", action="store_true", help="identities, shapes and timing only")
    ap.add_argument("--scratch", required=True, help="folder for the per-image Delta arrays (about 19 MB each)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.scratch, exist_ok=True)
    rec = Recorder()
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    lin = [i for i, t in enumerate(H.layer_types) if t == "linear_attention"]
    ids = scenes.DEV[a.start:a.start + a.n]
    assert len(ids) == a.n

    def sha(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    res = {"model": a.model, "dtype": a.dtype, "device": a.device, "split": "dev", "scene_ids": ids,
           "deltanet_layers": lin, "env": hz.env_info(os.path.join(ROOT, "code", "qwen", "g10.py")),
           "sha256": {f: sha(os.path.join(HERE, f)) for f in ("t3_state.py", "README.md")}}

    def block(img):
        """(prefix cache, recorded calls of the block, end cache, block length)."""
        enc = encode(H, [img], WORD["pair"]["W1"].format(c="a red square"), False)
        (ps, pe), = H.image_spans(enc)
        s_p, e_p = ps - 1, pe + 1
        assert s_p == C0, s_p
        emb, pos = H.embed(enc, [H.features([img])[0]])
        pre = R.run(None, emb, pos, 0, s_p)[0]
        rec.calls, rec.on = [], True
        end = R.run(copy.deepcopy(pre), emb, pos, s_p, e_p)[0]
        rec.on = False
        assert len(rec.calls) == len(lin), (len(rec.calls), len(lin))
        return pre, rec.calls, end, e_p - s_p

    t0 = time.time()
    blank = scenes.blank(scenes.BASE)
    items = [("blank", blank)]
    for sid in ids:
        ims = scenes.images(scenes.scene(sid))
        items += [(f"{sid}A", ims[0]), (f"{sid}B", ims[1])]
    if a.smoke:
        items = items[:3]
    ident = {"I_cache_final": 0.0, "I_prefix_same": 0.0, "n_recurrent_calls": 0, "l2_flag": True}
    T3a, T3b, T3b_F, T3c = [], [], [], {}
    pref = None
    blank_end = None
    marks = {}  # name -> Delta file
    for j, (name, img) in enumerate(items):
        pre, calls, end, nb = block(img)
        ident["n_recurrent_calls"] += rec.n_recurrent
        Delta = np.zeros((len(lin), *calls[0]["final"].shape), np.float32)
        ends = []
        for li, (l, c) in enumerate(zip(lin, calls)):
            cs = H.recurrent_state(end, l)[0].float().cpu()
            ident["I_cache_final"] = max(ident["I_cache_final"], float((cs - c["final"]).abs().max()))
            ident["l2_flag"] &= bool(c["l2"])
            p0 = H.recurrent_state(pre, l)[0].float().cpu()
            if pref is None or li >= len(pref):
                pref = (pref or []) + [p0]
            ident["I_prefix_same"] = max(ident["I_prefix_same"], float((p0 - pref[li]).abs().max()))
            Delta[li] = (c["final"] - c["init"]).numpy()
            ends.append(c["final"].numpy())
            if a.smoke:
                continue
            k = l2n(c["k"].double().numpy())
            v, g, beta = c["v"].double().numpy(), c["g"].double().numpy(), c["beta"].double().numpy()
            init = c["init"].double().numpy()
            # T3.a
            S = recurrence(init, k, v, g, beta)
            F = c["final"].double().numpy()
            T3a.append(float(max(np.linalg.norm(S[h] - F[h]) / np.linalg.norm(F[h]) for h in range(F.shape[0]))))
            Phi = transfer(k, g, beta)
            # T3.b (scene images): the model's own kernel from S = prefix state and S' = blank's end state
            if name != "blank":
                q_, k_, v_, g_, b_, kw = c["raw"]
                Sp = torch.as_tensor(blank_end[li])[None].to(q_.device)
                Fp = rec.chunk(q_, k_, v_, g=g_, beta=b_, chunk_size=c["chunk"], initial_state=Sp,
                               output_final_state=True, use_qk_l2norm_in_kernel=True)[1][0].detach().cpu().double().numpy()
                pred = np.einsum("hij,hjv->hiv", Phi, init - blank_end[li].astype(np.float64))
                num = np.linalg.norm((F - Fp) - pred)
                T3b.append(float(num / np.linalg.norm(pred)))
                T3b_F.append(float(num / np.linalg.norm(F)))
            # T3.c per head
            Gam = np.exp(g.sum(0))  # (h,)
            for h in range(k.shape[1]):
                K = k[:, h, :]  # (n, dk)
                r = int(np.linalg.matrix_rank(K))
                U, s, Vt = np.linalg.svd(K, full_matrices=True)
                Pperp = Vt[r:].T @ Vt[r:]
                dev = np.linalg.norm((Phi[h] - Gam[h] * np.eye(k.shape[2])) @ Pperp, 2) / Gam[h]
                T3c.setdefault("rank", []).append(r)
                T3c.setdefault("untouched", []).append(k.shape[2] - r)
                T3c.setdefault("gamma", []).append(float(Gam[h]))
                T3c.setdefault("dev_perp", []).append(float(dev))
                T3c.setdefault("layer", []).append(l)
                T3c.setdefault("image", []).append(name)
                if name.endswith("B"):  # carry the twin A's mark through B's block
                    D = np.load(marks[name[:-1] + "A"], mmap_mode="r")[li, h].astype(np.float64)
                    Dp, Ds = Pperp @ D, D - Pperp @ D
                    PhiDs = Phi[h] @ Ds
                    T3c.setdefault("off_layer", []).append(l)
                    T3c.setdefault("share_perp_in", []).append(float((Dp ** 2).sum() / (D ** 2).sum()))
                    T3c.setdefault("surv_span", []).append(float((PhiDs ** 2).sum() / max((Ds ** 2).sum(), 1e-300)))
                    T3c.setdefault("surv_perp", []).append(float(Gam[h] ** 2))
                    T3c.setdefault("share_perp_out", []).append(
                        float((Gam[h] ** 2 * (Dp ** 2).sum()) / max((Gam[h] ** 2 * (Dp ** 2).sum() + (PhiDs ** 2).sum()), 1e-300)))
        if name == "blank":
            blank_end = ends
        f = os.path.join(a.scratch, f"delta_{name}.npy")
        np.save(f, Delta)
        marks[name] = f
        for c in calls:
            c.pop("raw", None)
        print(f"{name} ({j + 1}/{len(items)}) block {nb} tokens  {time.time() - t0:.0f}s", flush=True)
    res["identity"] = ident
    res["block_tokens"] = nb
    res["timing_s"] = time.time() - t0
    if a.smoke:
        print(json.dumps({"identity": ident, "block_tokens": nb, "n_layers_recorded": len(lin),
                          "state_shape": list(calls[0]["final"].shape), "timing_s": res["timing_s"]}, indent=1))
        return
    # T3.d
    names = [nm for nm, _ in items]
    scene_of = [nm[:-1] if nm != "blank" else None for nm in names]
    arr = {nm: np.load(marks[nm], mmap_mode="r") for nm in names}
    shared, blank_cos, er_scene, er_blank = {}, {}, {}, {}
    for li, l in enumerate(lin):
        X = np.stack([np.asarray(arr[nm][li], np.float64).reshape(-1) for nm in names])
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        C = Xn @ Xn.T
        pairs = [(i, j) for i in range(1, len(names)) for j in range(i + 1, len(names)) if scene_of[i] != scene_of[j]]
        shared[l] = float(np.mean([C[i, j] for i, j in pairs]))
        blank_cos[l] = float(np.mean(C[0, 1:]))
        er_blank[l] = float(np.mean([erank(np.asarray(arr["blank"][li, h], np.float64))
                                     for h in range(arr["blank"].shape[1])]))
        er_scene[l] = float(np.mean([np.mean([erank(np.asarray(arr[nm][li, h], np.float64))
                                              for h in range(arr[nm].shape[1])]) for nm in names[1:]]))
    T3d = {"sharedness": shared, "scene_blank_cos": blank_cos, "erank_scene": er_scene, "erank_blank": er_blank,
           "shared_early": float(np.mean([shared[l] for l in EARLY])),
           "shared_late": float(np.mean([shared[l] for l in LATE])),
           "erank_scene_mean": float(np.mean(list(er_scene.values()))),
           "erank_blank_mean": float(np.mean(list(er_blank.values())))}
    T3d["pred_shared"] = T3d["shared_early"] > T3d["shared_late"]
    T3d["pred_erank"] = T3d["erank_blank_mean"] < T3d["erank_scene_mean"]
    c = {k_: np.asarray(v) for k_, v in T3c.items()}
    res["T3a"] = {"max_rel_err": float(max(T3a)), "pass": bool(max(T3a) <= 1e-4)}
    res["T3b"] = {"max_rel_err": float(max(T3b)), "max_rel_to_F": float(max(T3b_F)), "pass": bool(max(T3b) <= 1e-4),
                  "per_item": T3b}
    res["T3c"] = {"rank_max": int(c["rank"].max()), "untouched_min": int(c["untouched"].min()),
                  "dev_perp_max": float(c["dev_perp"].max()),
                  "pass": bool(c["rank"].max() < 128 and c["untouched"].min() >= 62 and c["dev_perp"].max() <= 1e-6),
                  "gamma_by_layer": {int(l): [float(np.min(c["gamma"][c["layer"] == l])),
                                              float(np.median(c["gamma"][c["layer"] == l])),
                                              float(np.max(c["gamma"][c["layer"] == l]))] for l in lin},
                  "offset_by_layer": {int(l): {kk: float(np.mean(c[kk][c["off_layer"] == l]))
                                               for kk in ("share_perp_in", "surv_span", "surv_perp", "share_perp_out")}
                                      for l in lin},
                  "raw": {k_: v.tolist() for k_, v in c.items()}}
    res["T3d"] = T3d
    json.dump(res, open(os.path.join(a.out, "t3_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
