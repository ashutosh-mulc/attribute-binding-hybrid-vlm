"""Exploratory re-analysis of E002 (G1) features: is the binding stored by co-location at the object's own cells?

G1's gating probe (c1) read features averaged over both objects. If each object's tokens carry its colour and shape
additively (binding by co-location), the two twins' pooled vectors are identical, so no probe of any kind on them
can beat the bag-of-words ceiling (0.50): that measure could not detect co-located binding. This script asks the
question that can: from the named object's own cells (oracle token mask, the "named" pool of E002), is its colour
linearly readable, and what does the same probe say on the OTHER object's cells (co-location predicts the other
colour, i.e. accuracy near 0)?

One colour probe across shapes (StandardScaler -> PCA -> logistic regression), trained on the non-held-out shape
pairs, tested on E002's held-out shape pairs; C and PCA size chosen by grouped 5-fold CV over training scenes
(no test data used for any choice). 95% bootstrap CIs over test scenes. CPU only; reads
results/qwen/E002/out/g1_features.npz. Post hoc (after the G1 decision), so exploratory: it does not change G1.
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import metrics  # noqa: E402
import scenes  # noqa: E402

GRID = [(C, k) for C in (0.001, 0.01, 0.1, 1.0) for k in (32, 128)]
LAYERS = (-1, 3, 7, 11, 15, 19, 23)


def main():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="results/qwen/E002/out/g1_features.npz")
    ap.add_argument("--out", default="results/qwen/E002/out/g1_named_reanalysis.json")
    a = ap.parse_args()
    z = np.load(a.features)
    L = [int(v) for v in z["layers"]]
    F = z["F_named"].astype(np.float32)  # [image, object j, layer, d]: mean over object j's own cells
    co, so = z["colour_of"], z["scene_of"]
    held = np.array([scenes.shape_pair(scenes.scene(int(s))) in scenes.HELDOUT_PAIRS for s in so[:, 0]])
    tr, te = np.nonzero(~held)[0], np.nonzero(held)[0]

    def fit(X, y, C, k):
        sc = StandardScaler().fit(X)
        pca = PCA(k, random_state=0).fit(sc.transform(X))
        clf = LogisticRegression(C=C, max_iter=5000).fit(pca.transform(sc.transform(X)), y)
        return lambda Z: clf.predict(pca.transform(sc.transform(Z)))

    def stack(idx, li, other):
        """Rows = (image, named object); features from the named object's cells, or (other=1) the other object's;
        label = the named object's colour."""
        X = np.concatenate([F[idx, (0 + other) % 2, li], F[idx, (1 + other) % 2, li]])
        y = np.concatenate([co[idx, 0], co[idx, 1]])
        g = np.concatenate([so[idx, 0], so[idx, 0]])
        return X, y, g

    out = {"n_train_rows": int(2 * len(tr)), "n_test_rows": int(2 * len(te)),
           "n_test_scenes": int(len(np.unique(so[te, 0]))), "layers": {}}
    for li, lay in enumerate(L):
        if lay not in LAYERS:
            continue
        Xtr, ytr, gtr = stack(tr, li, 0)
        cv = []
        for C, k in GRID:
            cv.append(np.mean([np.mean(fit(Xtr[i], ytr[i], C, k)(Xtr[j]) == ytr[j])
                               for i, j in GroupKFold(5).split(Xtr, ytr, gtr)]))
        C, k = GRID[int(np.argmax(cv))]
        f = fit(Xtr, ytr, C, k)
        Xo, yo, go = stack(te, li, 0)
        Xx, _, _ = stack(te, li, 1)
        own, oth = (f(Xo) == yo).astype(float), (f(Xx) == yo).astype(float)

        def per_scene(c):
            return np.array([c[go == s].mean() for s in np.unique(go)])

        out["layers"][str(lay)] = {"C": C, "pca": k, "cv_acc": float(max(cv)),
                                   "own_cells": metrics.boot(np.mean, per_scene(own)),
                                   "other_object_cells": metrics.boot(np.mean, per_scene(oth))}
        r = out["layers"][str(lay)]
        print(f"layer {lay:>3}: own {r['own_cells'][0]:.3f} [{r['own_cells'][1]:.3f}, {r['own_cells'][2]:.3f}]  "
              f"other {r['other_object_cells'][0]:.3f}  (C={C}, pca={k})", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
