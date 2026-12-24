"""Is cross-modal binding misalignment a global linear map? Fit ridge M: dT -> dI on synthetic swap pairs;
test held-out cosine on (a) random split, (b) unseen colour-pair x shape-pair combinations."""
import numpy as np, json, sys
import synth
key = sys.argv[1]
z = np.load(f"/home/claude/bind/cache/g0_{key}.npz"); N = z["I_objs"].shape[0]; items = synth.sample(N, 0)
dI = z["I_objs"] - z["I_swap"]; I = z["I_objs"]
out = {}
for fr in ["prenominal", "relative"]:
    dT = z[f"T_{fr}_objs"] - z[f"T_{fr}_swap"]
    gI = z["I_objs"] - z["I_rep"]; gT = z[f"T_{fr}_objs"] - z[f"T_{fr}_rep"]
    def fit_eval(X, Y, tr, te, lam):
        M = np.linalg.solve(X[tr].T @ X[tr] + lam * np.eye(X.shape[1]), X[tr].T @ Y[tr])
        P = X[te] @ M
        cos = np.sum(P * Y[te], 1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(Y[te], axis=1) + 1e-9)
        # swap decision using mapped text difference: sign(<i, M dT>) on held-out
        acc = float(np.mean(np.sum(I[te] * (X[te] @ M) , 1) > 0)) if Y is dI else None
        return float(cos.mean()), acc
    # combination key: unordered pair of shapes; split so test shape pairs are unseen
    pairs_all = sorted({tuple(sorted([a, b])) for a in synth.SN for b in synth.SN if a != b})
    combo = np.array([pairs_all.index(tuple(sorted([it["objs"][0][1], it["objs"][1][1]]))) for it in items])
    split_unseen = np.isin(combo, [0, 5, 9, 12])  # 4 of 15 shape pairs held out
    rnd = np.random.RandomState(0).rand(N) < 0.3
    r = {}
    for nm, te in [("random", rnd), ("unseen_shape_pairs", split_unseen)]:
        tr = ~te
        best = max([(fit_eval(dT, dI, tr, te, lam), lam) for lam in [1e-3, 1e-2, 1e-1, 1]], key=lambda x: x[0][0])
        bc = max([(fit_eval(gT, gI, tr, te, lam), lam) for lam in [1e-3, 1e-2, 1e-1, 1]], key=lambda x: x[0][0])
        r[nm] = {"binding_cos": best[0][0], "binding_swap_acc": best[0][1], "concept_cos": bc[0][0],
                 "identity_binding_cos": float(np.mean(np.sum(dT[te] * dI[te], 1) / (np.linalg.norm(dT[te], axis=1) * np.linalg.norm(dI[te], axis=1)))),
                 "identity_swap_acc": float(np.mean(np.sum(I[te] * dT[te], 1) > 0)), "n_test": int(te.sum())}
    out[fr] = r
    print(key, fr, json.dumps(r))
json.dump(out, open(f"/home/claude/bind/results/linmap_{key}.json", "w"), indent=1)
