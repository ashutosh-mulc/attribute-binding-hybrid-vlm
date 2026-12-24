"""G0: synthetic binding geometry. Usage: python g0_synth.py MODEL N"""
import sys, json, os, time
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
import lib, synth

key = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
OUT = f"../results/g0_{key}.json"; CACHE = f"../cache/g0_{key}.npz"
rng = np.random.RandomState(1)
items = synth.sample(N, seed=0)
# concept-change counterpart: recolour object 0 with an unused colour
for it in items:
    used = {it["objs"][0][0], it["objs"][1][0]}
    free = [c for c in synth.CN if c not in used]
    rep = [list(o) for o in it["objs"]]; rep[0][0] = free[rng.randint(len(free))]
    it["rep"] = rep

de = lib.DualEncoder(key)
t0 = time.time()
if os.path.exists(CACHE):
    z = dict(np.load(CACHE))
else:
    z = {}
    for nm in ["objs", "swap", "rep"]:
        ims = [synth.render(it[nm]) for it in items]
        y, pre = de.encode_image(ims, return_pre=True)
        z[f"I_{nm}"] = lib.nrm(y).numpy(); z[f"Ipre_{nm}"] = pre.numpy()
        print(nm, "images done", time.time() - t0, flush=True)
    for fr in synth.FRAMES:
        for nm in ["objs", "swap", "rep"]:
            caps = [synth.captions(it[nm], fr) for it in items]
            y, pre = de.encode_text(caps, return_pre=True)
            z[f"T_{fr}_{nm}"] = lib.nrm(y).numpy(); z[f"Tpre_{fr}_{nm}"] = pre.numpy()
    # order-reversed prenominal (b before a) for the original scene
    caps = [synth.captions(it["objs"], "prenominal", order=(1, 0)) for it in items]
    z["T_rev_objs"] = lib.nrm(de.encode_text(caps)).numpy()
    np.savez_compressed(CACHE, **z)
print("encoded", time.time() - t0, flush=True)

R = {"model": key, "N": N}
I, Is, Ir = z["I_objs"], z["I_swap"], z["I_rep"]
d = I.shape[1]

# 1. cross-modal accuracies
R["xmodal"] = {}
for fr in synth.FRAMES:
    T, Ts, Tr = z[f"T_{fr}_objs"], z[f"T_{fr}_swap"], z[f"T_{fr}_rep"]
    text_score = float(np.mean((I * T).sum(1) > (I * Ts).sum(1)))      # pick caption
    img_score = float(np.mean((I * T).sum(1) > (Is * T).sum(1)))      # pick image
    rep_score = float(np.mean((I * T).sum(1) > (I * Tr).sum(1)))      # concept replacement control
    R["xmodal"][fr] = {"swap_text": text_score, "swap_image": img_score, "replace_text": rep_score,
                       "dT_norm": float(np.linalg.norm(T - Ts, axis=1).mean()),
                       "gT_norm": float(np.linalg.norm(T - Tr, axis=1).mean()),
                       "text_self_cos": float((T * Ts).sum(1).mean())}
R["order_invariance_cos"] = float((z["T_prenominal_objs"] * z["T_rev_objs"]).sum(1).mean())
R["dI_norm"] = float(np.linalg.norm(I - Is, axis=1).mean()); R["gI_norm"] = float(np.linalg.norm(I - Ir, axis=1).mean())

# 2. unimodal binding probes: colour of shape s, for items containing s
def probe(E):
    accs = []
    ntr = int(0.7 * N)
    for s in synth.SN:
        X, y = [], []
        for n, it in enumerate(items):
            for o in it["objs"]:
                if o[1] == s:
                    X.append((n, E[n])); y.append(synth.CN.index(o[0]))
        idx = np.array([a for a, _ in X]); X = np.stack([b for _, b in X]); y = np.array(y)
        tr, te = idx < ntr, idx >= ntr
        if len(set(y[tr])) < 2: continue
        clf = LogisticRegression(max_iter=2000, C=10.0).fit(X[tr], y[tr])
        accs.append(clf.score(X[te], y[te]))
    return float(np.mean(accs))
R["probe_image"] = probe(I)
R["probe_text"] = {fr: probe(z[f"T_{fr}_objs"]) for fr in synth.FRAMES}

# 3. subspace geometry: swap (binding) vs replacement (concept) difference subspaces
def basis(M, k):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return Vt[:k].T, S
def mean_cos2(A, B):
    s = np.linalg.svd(A.T @ B, compute_uv=False)
    return float(np.mean(s ** 2)), s.tolist()
geo = {}
for fr in ["prenominal", "relative", "predicative"]:
    T, Ts, Tr = z[f"T_{fr}_objs"], z[f"T_{fr}_swap"], z[f"T_{fr}_rep"]
    dI, dT, gI, gT = I - Is, T - Ts, I - Ir, T - Tr
    g = {}
    for k in [1, 2, 4, 8, 16, 32]:
        BI, _ = basis(dI, k); BT, _ = basis(dT, k); CI, _ = basis(gI, k); CT, _ = basis(gT, k)
        g[k] = {"binding": mean_cos2(BI, BT)[0], "concept": mean_cos2(CI, CT)[0], "random": k / d}
    g["pair_cos_binding"] = float(np.mean(np.sum(lib_n(dI) * lib_n(dT), 1))) if False else None
    nd = lambda x: x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    g["pair_cos_binding"] = float(np.mean(np.sum(nd(dI) * nd(dT), 1)))
    g["pair_cos_concept"] = float(np.mean(np.sum(nd(gI) * nd(gT), 1)))
    # angles
    BI, _ = basis(dI, 8); BT, _ = basis(dT, 8); CI, _ = basis(gI, 8); CT, _ = basis(gT, 8)
    g["cos_binding_k8"] = mean_cos2(BI, BT)[1]; g["cos_concept_k8"] = mean_cos2(CI, CT)[1]
    # energy-vs-angle decomposition of the caption-choice margin <I, dT>
    m = np.sum(I * dT, 1)
    g["margin_mean"] = float(m.mean()); g["margin_std"] = float(m.std())
    g["margin_cos_mean"] = float(np.mean(np.sum(I * nd(dT), 1)))
    mc = np.sum(I * gT, 1)
    g["concept_margin_mean"] = float(mc.mean()); g["concept_margin_cos_mean"] = float(np.mean(np.sum(I * nd(gT), 1)))
    geo[fr] = g
R["geometry"] = geo

# 4. projection-head spectrum: how much does the projection amplify binding vs concept differences?
def proj_gain(W, Dpre, Gpre):
    # W: (P, D) linear map. gain = |W x| / |x|
    gd = np.linalg.norm(Dpre @ W.T, axis=1) / (np.linalg.norm(Dpre, axis=1) + 1e-9)
    gg = np.linalg.norm(Gpre @ W.T, axis=1) / (np.linalg.norm(Gpre, axis=1) + 1e-9)
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    ed = ((Dpre @ Vt.T) ** 2).mean(0); ed = ed / ed.sum()
    eg = ((Gpre @ Vt.T) ** 2).mean(0); eg = eg / eg.sum()
    return {"gain_binding": float(gd.mean()), "gain_concept": float(gg.mean()), "sv": S.tolist(),
            "energy_binding": ed.tolist(), "energy_concept": eg.tolist()}
Wt = (de.m.text_projection.weight if de.fam == "clip" else de.m.text_model.head.weight).numpy()
fr = "prenominal"
R["proj_text"] = proj_gain(Wt, z[f"Tpre_{fr}_objs"] - z[f"Tpre_{fr}_swap"], z[f"Tpre_{fr}_objs"] - z[f"Tpre_{fr}_rep"])
if de.fam == "clip":
    Wv = de.m.visual_projection.weight.numpy()
    R["proj_image"] = proj_gain(Wv, z["Ipre_objs"] - z["Ipre_swap"], z["Ipre_objs"] - z["Ipre_rep"])
json.dump(R, open(OUT, "w"), indent=1)
short = {k: v for k, v in R.items() if k not in ("geometry", "proj_text", "proj_image")}
print(json.dumps(short, indent=1))
for fr, g in geo.items():
    print(fr, {k: g[k] for k in [1, 8, 32]}, "pair_cos", g["pair_cos_binding"], g["pair_cos_concept"])
print("proj_text gains", R["proj_text"]["gain_binding"], R["proj_text"]["gain_concept"])
if "proj_image" in R: print("proj_image gains", R["proj_image"]["gain_binding"], R["proj_image"]["gain_concept"])
