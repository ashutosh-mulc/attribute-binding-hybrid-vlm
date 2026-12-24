"""Image-tower per-head decomposition of the pooled embedding on synthetic scenes (CLIP family).
Usage: python mech_image.py MODEL N"""
import sys, json, time
import numpy as np, torch
from sklearn.linear_model import RidgeClassifier
import lib, synth
key = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 600
de = lib.DualEncoder(key)
assert de.fam == "clip"
items = synth.sample(N, seed=0)
rng = np.random.RandomState(1)
for it in items:
    used = {it["objs"][0][0], it["objs"][1][0]}
    free = [c for c in synth.CN if c not in used]
    rep = [list(o) for o in it["objs"]]; rep[0][0] = free[rng.randint(len(free))]; it["rep"] = rep
vm = de.m.vision_model
g, b = vm.post_layernorm.weight, vm.post_layernorm.bias
Wv = de.m.visual_projection.weight
t0 = time.time()

def components(objs_key, keep_attn=False):
    comps, ys, attn = [], [], []
    for i in range(0, N, 50):
        ims = [synth.render(it[objs_key]) for it in items[i:i + 50]]
        pix = de.preprocess(ims)
        rec = {"heads": True, "attn": keep_attn, "resid": True}
        y = de.encode_image(pix=pix, rec=rec, bs=50)
        xL = rec["X"][-1][:, 0]  # final residual at CLS
        mu = xL.mean(-1, keepdim=True); sd = xL.var(-1, unbiased=False, keepdim=True).add(vm.post_layernorm.eps).sqrt()
        def lin(c):  # linearised LN + projection of a residual contribution (B,...,D)
            c = c - c.mean(-1, keepdim=True)
            return ((c * g) / sd.view(-1, *([1] * (c.dim() - 1)))) @ Wv.T
        H = torch.stack(rec["head_out"], 1)  # B, L, H, D
        Mo = torch.stack(rec["mlp_out"], 1)  # B, L, D
        ch = lin(H.reshape(H.shape[0], -1, H.shape[-1])).reshape(H.shape[0], H.shape[1], H.shape[2], -1)
        cm = lin(Mo)
        # residual from embeddings + biases = remainder
        tot = (vm.post_layernorm(xL)) @ Wv.T
        rem = tot - ch.sum((1, 2)) - cm.sum(1)
        comps.append((ch.numpy(), cm.numpy(), rem.numpy(), y.numpy()))
        if keep_attn and i == 0:
            attn = [A[:8, :, 0, 1:].numpy() for A in rec["A"]]  # first 8 images: CLS->patch attention
        print(objs_key, i, f"{time.time()-t0:.0f}s", flush=True)
    ch = np.concatenate([c[0] for c in comps]); cm = np.concatenate([c[1] for c in comps])
    rem = np.concatenate([c[2] for c in comps]); y = np.concatenate([c[3] for c in comps])
    return ch, cm, rem, y, attn

ch_o, cm_o, rem_o, y_o, attn = components("objs", keep_attn=True)
ch_s, cm_s, rem_s, y_s, _ = components("swap")
ch_r, cm_r, rem_r, y_r, _ = components("rep")
# decomposition check
recon = ch_o.sum((1, 2)) + cm_o.sum(1) + rem_o
R = {"model": key, "N": N, "decomp_err": float(np.abs(recon - y_o).max()), "y_norm": float(np.abs(y_o).max())}
L, H = ch_o.shape[1], ch_o.shape[2]
# text binding subspace from synthetic G0 cache
zt = np.load(f"/home/claude/bind/cache/g0_{key}.npz")
T, Ts, Tr = zt["T_prenominal_objs"][:N], zt["T_prenominal_swap"][:N], zt["T_prenominal_rep"][:N]
def basis(M, k): return np.linalg.svd(M, full_matrices=False)[2][:k].T
ST = basis(T - Ts, 8); SC = basis(T - Tr, 8)
dd = T.shape[1]
ny = np.linalg.norm(y_o, axis=1, keepdims=True)

def probe(E):
    ntr = int(0.7 * N); accs = []
    for s in synth.SN:
        X, y, idx = [], [], []
        for n, it in enumerate(items):
            for o in it["objs"]:
                if o[1] == s: X.append(E[n]); y.append(synth.CN.index(o[0])); idx.append(n)
        X, y, idx = np.stack(X), np.array(y), np.array(idx)
        tr, te = idx < ntr, idx >= ntr
        accs.append(RidgeClassifier(alpha=1.0).fit(X[tr], y[tr]).score(X[te], y[te]))
    return float(np.mean(accs))

def frac(Dm, S):  # fraction of difference energy inside subspace S
    return float(((Dm @ S) ** 2).sum() / ((Dm ** 2).sum() + 1e-12))

heat = {"bind_energy": np.zeros((L, H)), "concept_energy": np.zeros((L, H)), "bind_in_text_bind": np.zeros((L, H)),
        "concept_in_text_concept": np.zeros((L, H)), "probe": np.zeros((L, H)), "xmodal_bind_signal": np.zeros((L, H))}
for l in range(L):
    for h in range(H):
        dB = (ch_o[:, l, h] - ch_s[:, l, h]) / ny; dC = (ch_o[:, l, h] - ch_r[:, l, h]) / ny
        heat["bind_energy"][l, h] = float(np.linalg.norm(dB, axis=1).mean())
        heat["concept_energy"][l, h] = float(np.linalg.norm(dC, axis=1).mean())
        heat["bind_in_text_bind"][l, h] = frac(dB, ST)
        heat["concept_in_text_concept"][l, h] = frac(dC, SC)
        # signed cross-modal binding signal this head contributes to the caption-choice margin
        heat["xmodal_bind_signal"][l, h] = float(np.mean(np.sum((ch_o[:, l, h] / ny) * (T - Ts), 1)))
        heat["probe"][l, h] = probe(ch_o[:, l, h])
    print("layer", l, f"{time.time()-t0:.0f}s", flush=True)
R["heat"] = {k: v.tolist() for k, v in heat.items()}
R["random_frac"] = 8 / dd
R["mlp"] = {"bind_energy": [float(np.linalg.norm((cm_o[:, l] - cm_s[:, l]) / ny, axis=1).mean()) for l in range(L)],
            "concept_energy": [float(np.linalg.norm((cm_o[:, l] - cm_r[:, l]) / ny, axis=1).mean()) for l in range(L)],
            "probe": [probe(cm_o[:, l]) for l in range(L)]}
# cumulative (layer-truncated) pooled probe: sum of components up to layer l
cum = rem_o.copy(); R["cum_probe"] = []
for l in range(L):
    cum = cum + ch_o[:, l].sum(1) + cm_o[:, l]
    R["cum_probe"].append(probe(cum))
json.dump(R, open(f"/home/claude/bind/results/mech_image_{key}.json", "w"))
np.savez_compressed(f"/home/claude/bind/cache/attn_img_{key}.npz", *attn)
print("decomp err", R["decomp_err"], "top bind heads",
      np.dstack(np.unravel_index(np.argsort(-heat["bind_energy"].ravel())[:6], (L, H)))[0].tolist())
print("cum probe", np.round(R["cum_probe"], 3))
