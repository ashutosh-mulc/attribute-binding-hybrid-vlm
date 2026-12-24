"""Swap-quadruple contrasts (overleaf_newwriteup/acl_main.tex Sec. 3) and paired bootstrap.

S = [[a, b], [c, d]]: images in rows (A, B), captions in columns (A, B), correct matches on the diagonal.
H = (a-b-c+d)/2 interaction, B = (a-b+c-d)/2 caption preference, A = (a+b-c-d)/2 image preference.
pairing iff H > 0; both caption choices iff H > |B|; strict (Winoground group) iff H > max(|A|, |B|).
"""
import numpy as np


def contrasts(S):
    S = np.asarray(S, dtype=np.float64)
    a, b, c, d = S[..., 0, 0], S[..., 0, 1], S[..., 1, 0], S[..., 1, 1]
    H = (a - b - c + d) / 2
    B = (a - b + c - d) / 2
    A = (a + b - c - d) / 2
    return H, A, B


def decisions(S):
    H, A, B = contrasts(S)
    return {"pairing": H > 0, "choice": H > np.abs(B), "strict": H > np.maximum(np.abs(A), np.abs(B))}


def summary(S):
    H, A, B = contrasts(S)
    dec = decisions(S)
    out = {k: float(np.mean(v)) for k, v in dec.items()}
    out.update(H_mean=float(np.mean(H)), A_abs_mean=float(np.mean(np.abs(A))),
               B_abs_mean=float(np.mean(np.abs(B))),
               AB_max_mean=float(np.mean(np.maximum(np.abs(A), np.abs(B)))), n=int(len(H)))
    return out


def boot(stat, *arrays, n=5000, seed=2027, alpha=0.05):
    """Paired bootstrap over items (rows shared by all arrays). Returns (point, lo, hi)."""
    arrays = [np.asarray(x) for x in arrays]
    m = len(arrays[0])
    rng = np.random.RandomState(seed)
    pt = float(stat(*arrays))
    vals = np.empty(n)
    for i in range(n):
        idx = rng.randint(0, m, m)
        vals[i] = stat(*[x[idx] for x in arrays])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return pt, float(lo), float(hi)
