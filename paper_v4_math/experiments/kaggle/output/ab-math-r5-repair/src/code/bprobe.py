"""Colour-of-shape probe trained and tested on scenes together with their colour-swapped twins.
Twins share the bag of words but have opposite answers, so any BoW representation scores exactly 0.5."""
import numpy as np
from sklearn.linear_model import LogisticRegression
import synth

def bind_probe(E, Es, items, frac=0.7, C=10.0, std=False):
    n = len(items); ntr = int(frac * n)
    accs = []
    for s in synth.SN:
        X, y, idx = [], [], []
        for k, (M, key) in enumerate([(E, "objs"), (Es, "swap")]):
            for i, it in enumerate(items):
                for o in it[key]:
                    if o[1] == s:
                        X.append(M[i]); y.append(synth.CN.index(o[0])); idx.append(i)
        X, y, idx = np.stack(X), np.array(y), np.array(idx)
        tr, te = idx < ntr, idx >= ntr
        if std:
            from sklearn.preprocessing import StandardScaler
            sc = StandardScaler().fit(X[tr]); X = sc.transform(X)
        clf = LogisticRegression(max_iter=4000, C=C).fit(X[tr], y[tr])
        accs.append(clf.score(X[te], y[te]))
    return float(np.mean(accs))
