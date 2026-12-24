"""Activation patching in the text tower: patch the residual stream at (layer, position) from the colour-swapped
caption into the original caption and measure how much of the full swap difference appears in the final embedding.
Usage: python patch_text.py MODEL"""
import sys, json, time
import numpy as np, torch
import lib, synth
key = sys.argv[1]
de = lib.DualEncoder(key)
N = 100
items = synth.sample(N, seed=3)
frames = ["prenominal", "relative", "predicative"]
R = {"model": key}
t0 = time.time()

def run(ids, pool, patch=None):
    """patch: (layer, pos, tensor B,D) replaces residual at the *output* of layer l at position pos."""
    x = de.text_embed_tokens(ids); T = ids.shape[1]
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None] if de.causal else None
    if patch is not None and patch[0] == -1:
        x = x.clone(); x[:, patch[1]] = patch[2]
    states = [x]
    for l in range(de.nT):
        x = de.T.layer(l, x, mask=mask)
        if patch is not None and patch[0] == l:
            x = x.clone(); x[:, patch[1]] = patch[2]
        states.append(x)
    y = lib.nrm(de.text_head(x[torch.arange(x.shape[0]), pool]))
    return y, states

for fr in frames:
    caps = [synth.captions(it["objs"], fr) for it in items]
    caps_s = [synth.captions(it["swap"], fr) for it in items]
    ids, pool = de.tokenize(caps); ids_s, pool_s = de.tokenize(caps_s)
    assert ids.shape == ids_s.shape and bool((pool == pool_s).all()), "token alignment broken"
    # keep only items whose token layout is identical (colours single-token)
    same_len = ((ids != ids_s).sum(1) == 2)
    ids, ids_s, pool = ids[same_len], ids_s[same_len], pool[same_len]
    y0, S0 = run(ids, pool); y1, S1 = run(ids_s, pool)
    full = (y1 - y0).norm(dim=-1)
    T = ids.shape[1]
    # positions relative to the template; for SigLIP only content positions are patched (+ the pooled position)
    npos = int(pool.max().item()) + 1 if de.causal else int((ids[0] != de.tok.pad_token_id).sum().item()) + 1
    pos_list = list(range(npos)) + ([T - 1] if not de.causal else [])
    eff = np.zeros((de.nT + 1, len(pos_list)))
    for li, l in enumerate(range(-1, de.nT)):
        for pj, p in enumerate(pos_list):
            y, _ = run(ids, pool, patch=(l, p, S1[li][:, p]))
            # fraction of the swap difference recovered along the swap direction
            eff[li, pj] = float(((y - y0) * (y1 - y0)).sum(-1).div(full ** 2).mean())
    toks = de.tok.convert_ids_to_tokens(ids[0].tolist())
    R[fr] = {"eff": eff.tolist(), "tokens": [toks[p] for p in pos_list], "n": int(same_len.sum()), "positions": pos_list}
    print(fr, "n", int(same_len.sum()), [toks[p] for p in pos_list], f"{time.time()-t0:.0f}s", flush=True)
    print(np.round(eff[[0, 3, 6, 9, 12]], 2))
json.dump(R, open(f"/home/claude/bind/results/patch_{key}.json", "w"))
