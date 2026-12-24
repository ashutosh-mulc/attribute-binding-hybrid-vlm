import numpy as np, json, sys
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import synth, lib
key = sys.argv[1]
z = np.load(f"/home/claude/bind/cache/g0_{key}.npz"); N = z["I_objs"].shape[0]; items = synth.sample(N, 0)
de = lib.DualEncoder(key)
W = (de.m.text_projection.weight if de.fam == "clip" else de.m.text_model.head.weight).numpy()
b = None if de.fam == "clip" else de.m.text_model.head.bias.numpy()
S = np.linalg.svd(W, compute_uv=False); print("W", W.shape, "sv max/min", S[0], S[-1], "cond", S[0] / S[-1])
def twin(E, Es, C, std):
    n = N; ntr = int(0.7 * n); accs = []
    for s in synth.SN:
        X, y, idx = [], [], []
        for M, k in [(E, "objs"), (Es, "swap")]:
            for i, it in enumerate(items):
                for o in it[k]:
                    if o[1] == s: X.append(M[i]); y.append(synth.CN.index(o[0])); idx.append(i)
        X, y, idx = np.stack(X), np.array(y), np.array(idx); tr = idx < ntr
        if std: sc = StandardScaler().fit(X[tr]); X = sc.transform(X)
        accs.append(LogisticRegression(max_iter=5000, C=C).fit(X[tr], y[tr]).score(X[~tr], y[~tr]))
    return float(np.mean(accs))
for fr in ["prenominal", "relative", "predicative"]:
    pre, pres = z[f"Tpre_{fr}_objs"].astype(np.float32), z[f"Tpre_{fr}_swap"].astype(np.float32)
    proj, projs = pre @ W.T, pres @ W.T  # unnormalised projection
    post, posts = z[f"T_{fr}_objs"], z[f"T_{fr}_swap"]
    r = {}
    for nm, (a, c) in {"pre": (pre, pres), "proj_unnorm": (proj, projs), "post_norm": (post, posts)}.items():
        r[nm] = (round(twin(a, c, 1.0, True), 3), round(twin(a, c, 100.0, True), 3))
    print(fr, r, flush=True)
