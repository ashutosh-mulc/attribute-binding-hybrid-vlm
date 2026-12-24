"""E010: does the "Picture N:" label format change what the DeltaNet-state rewind does to telling two images apart?
(experiments/E010-labels/README.md)

Machinery as E007 (code/qwen/g5.py Runner, imported; g7.py is not touched): every image is encoded on its own, each
condition runs a prefix, the second image's block, then every question text from copies of the cache.

Formats
  U  the E007 prompt: images back to back, nothing between them ("<|vision_start|>..<|vision_end|><|vision_start|>..").
  L  Qwen3.5's own chat-template option add_vision_id: "Picture 1: <image>Picture 2: <image>" (5 label tokens each).
Question wordings
  W1 the E007 wording ("the first image" / "the last image").
  W2 refers to the label ("Picture 1" / "Picture 2"); only in format L.
Rewinds of the second block (first image P, second image Q; S0 = DeltaNet recurrent + conv states after the 3-token
chat prefix, S1 = the same after the chat prefix and P's label); the attention KV is never touched:
  usual   nothing.
  rwA     at Q's <|vision_start|>: states := S1 (the E007 definition; Q's label, if any, was read with P's state).
  rwB     at the start of Q's block, before its label: states := S0; Q's label and image are read from the clean state.
          In format U there is no label, so rwA = rwB = the E007 rewind.
  rwB_R6  rwB, and the question/answer tokens cannot attend to P's block (label included).
Arms
  recall  the question is about the FIRST image P; Q = P's twin or an unrelated scene ("other").
  pair    the question is about the LAST image (target); P = the target's twin or "other".
  alone   the single image with the same question (U: no label tokens; L: "Picture 1: <image>").
Quadruple rows = the asked-about image in {A, B} of a scene, columns = captions A, B (as g7.py).

Identities (first --route-n scenes, recall layout, W1 true caption), the same route on both sides: I10_split (one chunk
[0, Q's vision_start) vs the split at Q's label), I10_noop (DeltaNet states mixed in from a second prefill), both
limit 1e-4 in float32; I10_plain (chunked vs the plain HF forward with per-image features), limit 1e-3.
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
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import harness as hz  # noqa: E402
import metrics  # noqa: E402
import scenes  # noqa: E402
from g5 import T3, Runner  # noqa: E402
from g7 import T4  # noqa: E402

WORD = {"recall": {"W1": T4, "W2": 'Does Picture 1 show "{c}"? Please answer yes or no.'},
        "pair": {"W1": T3, "W2": 'Does Picture 2 show "{c}"? Please answer yes or no.'}}
C0 = 3  # chat prefix: <|im_start|> user \n
LIM = {"I10_split": 1e-4, "I10_noop": 1e-4, "I10_plain": 1e-3}


def encode(H, imgs, question, label):
    content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": question}]
    kw = {"add_vision_id": True} if label else {}
    txt = H.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False, **kw)
    enc = H.proc(text=[txt], images=list(imgs), return_tensors="pt")
    return {k: v.to(H.device) for k, v in enc.items()}


class Probe:
    def __init__(self, H, R):
        self.H, self.R = H, R

    def cont(self, prefix, E, s, e, cap_cols=None):
        """Chunk [s, e) on a copy of `prefix` (from E[0]), then every text of E from copies; returns scores."""
        R = self.R
        cache_t = R.run(copy.deepcopy(prefix), *E[0], s, e)[0]
        out = []
        for j, (emb, pos) in enumerate(E):
            L = emb.shape[1]
            cm = R.mask(e, L - e, rows=list(range(L - e)), cols=cap_cols) if cap_cols is not None else None
            c = copy.deepcopy(cache_t) if j < len(E) - 1 else cache_t
            out.append(R.run(c, emb, pos, e, L, mask=cm, logits=True)[1])
        return out

    def single(self, encs, feats):
        H, R = self.H, self.R
        (ps, pe), = H.image_spans(encs[0])
        s_p, e_p = ps - 1, pe + 1
        for e_ in encs:
            assert torch.equal(e_["input_ids"][0][:e_p], encs[0]["input_ids"][0][:e_p])
        E = [H.embed(e_, feats) for e_ in encs]
        pre = R.run(None, *E[0], 0, s_p)[0]
        return self.cont(pre, E, s_p, e_p)

    def layout(self, enc):
        (ps, pe), (qs, qe) = self.H.image_spans(enc)
        return {"s_p": ps - 1, "lq": pe + 1, "s_q": qs - 1, "e_q": qe + 1}

    def two(self, encs, feats, label, r6=False):
        """First block P = images[0], second block Q = images[1]; returns {variant: [score per text]}."""
        H, R = self.H, self.R
        g = self.layout(encs[0])
        s_p, lq, s_q, e_q = g["s_p"], g["lq"], g["s_q"], g["e_q"]
        assert s_p == C0 + (5 if label else 0) and (lq < s_q) == label and (s_q - lq == (5 if label else 0))
        for e_ in encs:
            assert torch.equal(e_["input_ids"][0][:e_q], encs[0]["input_ids"][0][:e_q])
        E = [H.embed(e_, feats) for e_ in encs]
        emb, pos = E[0]
        S0 = R.run(None, emb, pos, 0, C0)[0]
        S1 = R.run(None, emb, pos, 0, s_p)[0]
        A = R.run(None, emb, pos, 0, lq)[0]  # chat prefix, P's label, P's block
        Upre = R.run(copy.deepcopy(A), emb, pos, lq, s_q)[0] if label else A  # + Q's label, read with P's state
        out = {"usual": self.cont(Upre, E, s_q, e_q)}
        if label:
            out["rwA"] = self.cont(H.mix_cache(Upre, S1, "gdn"), E, s_q, e_q)
            B = H.mix_cache(A, S0, "gdn")
            B = R.run(B, emb, pos, lq, s_q)[0]
        else:
            B = H.mix_cache(A, S0, "gdn")
        out["rwB"] = self.cont(B, E, s_q, e_q)
        if r6:
            out["rwB_R6"] = self.cont(B, E, s_q, e_q, cap_cols=(C0, lq))
        return out


def identities(P, H, R, ims, tf, caps):
    ident = {}
    for label, tag in ((False, "_U"), (True, "_L")):
        enc = encode(H, [ims[0], ims[1]], WORD["recall"]["W1"].format(c=caps[0]), label)
        feats = [tf[0], tf[1]]
        g = P.layout(enc)
        s_q, e_q, lq = g["s_q"], g["e_q"], g["lq"]
        E = [H.embed(enc, feats)]
        emb, pos = E[0]
        whole = R.run(None, emb, pos, 0, s_q)[0]
        v_whole = P.cont(whole, E, s_q, e_q)[0]

        def pre():
            A = R.run(None, emb, pos, 0, lq)[0]
            return R.run(copy.deepcopy(A), emb, pos, lq, s_q)[0] if label else A
        U1, U2 = pre(), pre()
        v_split = P.cont(U1, E, s_q, e_q)[0]
        v_noop = P.cont(H.mix_cache(U1, U2, "gdn"), E, s_q, e_q)[0]
        v_plain = H.score_feats(enc, feats)
        ident["I10_split" + tag] = abs(v_whole - v_split)
        ident["I10_noop" + tag] = abs(v_whole - v_noop)
        ident["I10_plain" + tag] = abs(v_whole - v_plain)
    return ident


def auc(s):
    p = np.concatenate([s[:, 0, 0], s[:, 1, 1]])
    n = np.concatenate([s[:, 0, 1], s[:, 1, 0]])
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


def describe(S):
    S = np.asarray(S, float)
    H, A, B = metrics.contrasts(S)
    d = metrics.decisions(S)
    ans = (((S[:, 0, 0] > 0).astype(float) + (S[:, 1, 1] > 0) + (S[:, 0, 1] <= 0) + (S[:, 1, 0] <= 0)) / 4)
    return {"H": float(H.mean()), "pairing": float(d["pairing"].mean()), "strict": float(d["strict"].mean()),
            "answer_acc": float(ans.mean()), "yes_rate": float((S > 0).mean()), "auc": auc(S)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--start", type=int, default=100, help="index into the dev seeds 2000-2149")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--route-n", type=int, default=2)
    ap.add_argument("--ctx", default="twin", choices=["twin", "other", "both"],
                    help="second-image contexts to run: the colour-swapped twin, an unrelated scene, or both")
    ap.add_argument("--smoke", action="store_true", help="print identities, timing and finiteness only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H = hz.Harness(a.model, a.dtype, a.device)
    R = Runner(H)
    P = Probe(H, R)
    ids = scenes.DEV[a.start:a.start + a.n]
    assert len(ids) == a.n, (len(ids), a.n)
    root = os.path.join(HERE, "..", "..")

    def sha(p):
        p = os.path.join(root, p)
        return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    res = {"model": a.model, "dtype": a.dtype, "device": a.device, "split": "dev", "scene_ids": ids,
           "env": hz.env_info(__file__), "sha256": {"g10.py": sha("code/qwen/g10.py"),
                                                    "README": sha("experiments/E010-labels/README.md")}}
    S = collections.defaultdict(list)
    REP = collections.defaultdict(list)
    ident = {}
    t0 = time.time()
    for k, sid in enumerate(ids):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
        reps = [scenes.replacement(sc, "objs"), scenes.replacement(sc, "swap")]
        tf = [H.features([im])[0] for im in ims]
        other = scenes.images(scenes.scene(ids[(k + 1) % len(ids)]))[0]
        fo = H.features([other])[0]
        if k < a.route_n:
            for key, v in identities(P, H, R, ims, tf, caps).items():
                ident[key] = max(ident.get(key, 0.0), v)
            print("identities", {k_: round(v_, 8) for k_, v_ in ident.items()}, flush=True)
        if k == 0:
            e_ = encode(H, [ims[0], ims[1]], WORD["recall"]["W1"].format(c=caps[0]), True)
            res["layout_L"] = {"ids_before_first_image": e_["input_ids"][0][:P.layout(e_)["s_p"]].tolist(),
                               **P.layout(e_)}
        m = collections.defaultdict(lambda: [[0.0, 0.0], [0.0, 0.0]])
        rp = collections.defaultdict(lambda: [False, False])

        def put(key, x, sc3):
            m[key][x][x], m[key][x][1 - x] = sc3[0], sc3[1]
            if len(sc3) == 3:
                rp[key][x] = bool(sc3[0] > sc3[2])
        for x in (0, 1):
            for fmt in ("U", "L"):
                label = fmt == "L"
                wds = ("W1",) if fmt == "U" else ("W1", "W2")
                tr = [WORD["recall"][w].format(c=t) for w in wds for t in (caps[x], caps[1 - x], reps[x])]
                tp = [WORD["pair"][w].format(c=t) for w in wds for t in (caps[x], caps[1 - x])]
                sc_ = P.single([encode(H, [ims[x]], t, label) for t in tr], [tf[x]])
                for i, w in enumerate(wds):
                    put(f"recall|{fmt}|alone|usual|{w}", x, sc_[3 * i:3 * i + 3])
                if a.ctx != "twin":  # the clean baseline of the harm comparison (only the unrelated-scene pass)
                    sc_ = P.single([encode(H, [ims[x]], WORD["pair"]["W1"].format(c=t), label)
                                    for t in (caps[x], caps[1 - x])], [tf[x]])
                    put(f"pair|{fmt}|alone|usual|W1", x, sc_)
                for ctx, (qim, qf) in {"twin": (ims[1 - x], tf[1 - x]), "other": (other, fo)}.items():
                    if a.ctx != "both" and ctx != a.ctx:
                        continue
                    out = P.two([encode(H, [ims[x], qim], t, label) for t in tr], [tf[x], qf], label)
                    for var, scs in out.items():
                        for i, w in enumerate(wds):
                            put(f"recall|{fmt}|{ctx}|{var}|{w}", x, scs[3 * i:3 * i + 3])
                    out = P.two([encode(H, [qim, ims[x]], t, label) for t in tp], [qf, tf[x]], label,
                                r6=(ctx == "twin"))
                    for var, scs in out.items():
                        for i, w in enumerate(wds):
                            put(f"pair|{fmt}|{ctx}|{var}|{w}", x, scs[2 * i:2 * i + 2])
        for key, v in m.items():
            S[key].append(v)
        for key, v in rp.items():
            if key.startswith("recall"):
                REP[key].append(v)
        print(f"scene {k + 1}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
    res["timing_s"] = time.time() - t0
    res["s_per_scene"] = res["timing_s"] / len(ids)
    res["identity"] = ident
    res["identity_ok"] = bool(all(v <= LIM[k.rsplit("_", 1)[0]] for k, v in ident.items()))
    res["finite"] = bool(all(np.all(np.isfinite(np.asarray(v, float))) for v in S.values()))
    res["n_conditions"] = len(S)
    if a.smoke:
        print(json.dumps({"identity": ident, "identity_ok": res["identity_ok"], "finite": res["finite"],
                          "n_conditions": len(S), "s_per_scene": res["s_per_scene"],
                          "layout_L": {k: v for k, v in res["layout_L"].items() if k != "ids_before_first_image"}},
                         indent=1))
        return
    res["scores"] = {k: np.asarray(v, float).tolist() for k, v in S.items()}
    res["replacement_acc"] = {k: float(np.mean(v)) for k, v in REP.items()}
    res["describe"] = {k: describe(v) for k, v in S.items()}
    res["ctx"] = a.ctx
    json.dump(res, open(os.path.join(a.out, "g10_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("done", a.out, flush=True)  # the gate is computed by scripts/e010_gate.py from the saved scores


if __name__ == "__main__":
    main()
