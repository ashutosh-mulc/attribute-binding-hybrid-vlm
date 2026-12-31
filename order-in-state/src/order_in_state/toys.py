"""Toy gated DeltaNets whose memory can be looked at. Everything drawn is computed with the real update rule.

Keys are places on a sheet: k(x, y) is a unit-norm Gaussian bump, so k.k' falls off with distance.
Values are ink. Reading the state with every key therefore gives a picture of what is remembered.
"""
from __future__ import annotations

import numpy as np

BG = np.array([13, 20, 38]) / 255                       # what an empty memory reads as


class Sheet:
    """A memory of one toy head. ink[y, x, colour] is the state; one key per place."""

    def __init__(self, w=1.3, h=1.0, res=240, sigma=0.007):
        self.w, self.h, self.sigma, self.res = w, h, sigma, res
        self.ink = np.zeros((int(res * h), int(res * w), 3))
        self.r = int(np.ceil(5 * sigma * res))

    def write(self, tokens, inks, alpha=1.0, beta=0.7):
        """One gated delta-rule step per token: decay the whole state, then correct what this token's key reads."""
        level = 1.0                                         # the decay is common to all entries, so it is kept as a factor
        for (x, y), ink in zip(tokens, inks):
            cx, cy = int(round(x * self.res)), int(round(y * self.res))
            y0, y1, x0, x1 = max(cy - self.r, 0), min(cy + self.r + 1, self.ink.shape[0]), max(cx - self.r, 0), min(cx + self.r + 1, self.ink.shape[1])
            if y1 <= y0 or x1 <= x0:
                continue
            gy, gx = np.arange(y0, y1) / self.res - y, np.arange(x0, x1) / self.res - x
            k = np.exp(-(gy[:, None] ** 2 + gx[None] ** 2) / (2 * self.sigma ** 2)); k /= np.linalg.norm(k)
            level *= alpha
            M = self.ink[y0:y1, x0:x1]
            read = np.tensordot(k, M, 2) * level
            M += beta * k[..., None] * (ink - read) / level
        self.ink *= level
        return self

    def picture(self):
        """Read the state with every key on the sheet."""
        from scipy.ndimage import gaussian_filter
        s = self.sigma * self.res
        return np.stack([gaussian_filter(self.ink[..., c], s, truncate=5) for c in range(3)], -1) * np.sqrt(4 * np.pi) * s


def _ramp(cols, n):
    c = np.array([[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in cols]) / 255
    t = np.linspace(0, len(c) - 1, n)
    return np.stack([np.interp(t, range(len(c)), c[:, j]) for j in range(3)], 1)


COOL, WARM = ("#8CF0C8", "#22C1C3", "#3A86E0", "#7B5BE0", "#22C1C3", "#8CF0C8"), ("#FFD95A", "#FF9A3C", "#FF5D5D", "#E83E8C", "#FF9A3C", "#FFD95A")
R0, R1 = 0.17, 0.74


def spirals(n, turn, shift=0.0, colours=COOL, slots=None):
    """n spiral strands on a square sheet, all written from the centre outwards. turn = +1 or -1 is the handedness."""
    slots = slots or n
    pts, inks, C = [], [], _ramp(colours, n + 1)[:n]
    r = R0
    while r < R1:
        gap = 2 * np.pi * r * np.sin(np.pi / 4) / slots                                # distance to the next strand
        half = 0.24 * gap
        rows = np.linspace(-half, half, max(1, int(np.ceil(2 * half / 0.013)) + 1))
        for i in range(n):
            th = 2 * np.pi * (i + shift) / n + turn * np.log(r / R0)
            c, s_ = np.cos(th), np.sin(th)
            t = np.array([c - turn * s_, s_ + turn * c]) / np.sqrt(2)                  # direction of travel, 45 degrees outwards
            for o in rows:
                x, y = 0.5 + r * c - o * t[1], 0.5 + r * s_ + o * t[0]
                if -0.03 < x < 1.03 and -0.03 < y < 1.03:
                    pts.append((x, y)); inks.append(C[i] - BG)
        r += 0.0138 * np.sin(np.pi / 4)
    return np.array(pts), np.array(inks)


def weaves(left=0.42, n=7):
    """Two groups of strands written in either order. left = share of the first group that survives the second."""
    A = spirals(n, 1, 0.0, COOL, 2 * n)
    apart = spirals(n, 1, 0.5, WARM, 2 * n)
    wide = spirals(n + 2, 1, 0.0, COOL, 1.45 * (n + 2)), spirals(n + 2, -1, 0.25, WARM, 1.45 * (n + 2))        # crossing strands have more room
    out = {}
    for name, (A, B), fade, g in (("apart", (A, apart), 1, 1), ("cross", wide, 1, 1), ("fade", (A, apart), left, 1), ("ghost", (A, apart), left, 1 / left)):
        aA, aB = fade ** (1 / len(A[0])), fade ** (1 / len(B[0]))
        ab = Sheet(1.0, res=380).write(A[0], A[1], aA).write(B[0], B[1], aB)
        ba = Sheet(1.0, res=380).write(B[0], B[1] * g, aB).write(A[0], A[1] / g, aA)   # ghost: warm first but stronger, cool second but weaker
        out[name] = ab.picture(), ba.picture()
    ref = np.linalg.norm(out["apart"][0], axis=-1)
    level = np.percentile(ref, 80) / np.linalg.norm(np.concatenate([A[1], B[1]]), axis=1).mean()      # one display factor for all panels
    return {k: tuple(x / level for x in v) for k, v in out.items()}


def order_landscape(n=26, d=48, m=8, tokens=16, reps=24, seed=0):
    """Order signal |S(AB) - S(BA)| / (|S(AB)| + |S(BA)|) over key overlap and total fading."""
    r = np.random.default_rng(seed)
    cs, fs, Z = np.linspace(0, 1, n), np.linspace(0, 1, n), np.zeros((n, n))
    def run(S, K, V, b, a):
        for k, v, bb in zip(K, V, b):
            S = a * S
            S = S + bb * np.outer(k, v - k @ S)
        return S
    for _ in range(reps):
        Q = np.linalg.qr(r.normal(size=(d, 2 * m)))[0]
        CA, CB = r.normal(size=(tokens, m)), r.normal(size=(tokens, m))
        CA, CB = (c / np.linalg.norm(c, axis=1, keepdims=True) for c in (CA, CB))
        VA, VB = r.normal(size=(2, tokens, 12)); bA, bB = r.uniform(0.3, 0.9, (2, tokens))
        for i, c in enumerate(cs):
            KA, KB = CA @ Q[:, :m].T, CB @ (c * Q[:, :m] + np.sqrt(1 - c * c) * Q[:, m:]).T
            for j, f in enumerate(fs):
                a = max(1 - f, 1e-3) ** (1 / tokens); O = np.zeros((d, 12))
                ab, ba = run(run(O, KA, VA, bA, a), KB, VB, bB, a), run(run(O, KB, VB, bB, a), KA, VA, bA, a)
                Z[j, i] += np.linalg.norm(ab - ba) / (np.linalg.norm(ab) + np.linalg.norm(ba)) / reps
    return cs, fs, Z


def histories(n=16000, seed=0, d=32, dv=16, mark=0.6):
    """Random histories of two orthogonal memories: random strengths, random fading, either order.
    Returns what a reader finds in the final state: strength of A and B, and the trace each left in the other."""
    r = np.random.default_rng(seed)
    kA, kB = np.eye(d)[0], np.eye(d)[1]
    uA, uB = np.linalg.qr(r.normal(size=(dv, 2)))[0].T
    rows = []
    for first in (0, 1):
        for _ in range(n // 2):
            sA, sB = np.exp(r.normal(0, 0.45, 2)); a = r.uniform(0.35, 0.95)
            S = np.zeros((d, dv))
            order = [(kA, sA * uA, kB), (kB, sB * uB, kA)]
            for i, (k, v, other) in enumerate(order if first == 0 else order[::-1]):
                S = a * S if i else S
                v = v + mark * (other @ S)                 # the query of the new item reads the older one and is marked by it
                S = S + np.outer(k, v - k @ S)
            S = S + r.normal(0, 0.03, S.shape)
            rows.append((first, kA @ S @ uA, kB @ S @ uB, kB @ S @ uA, kA @ S @ uB))
    return np.array(rows)


def valley(n=160, age0=0.55, s0=1.0):
    """Mismatch between one true history and every (strength, fading) alternative for the older memory."""
    s, a = np.linspace(0.3, 2.4, n), np.linspace(0.12, 1.0, n)
    SS, AA = np.meshgrid(s, a)
    return s, a, np.abs(SS * AA - s0 * age0), age0 * s0
