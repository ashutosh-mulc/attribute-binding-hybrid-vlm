"""Numerical checks of the theory for "Present but Unreadable" (CPU, numpy only).

Setting. A swap quadruple: twin images x+ (obj1 = (i, j), obj2 = (k, l)) and x- (obj1 = (k, j), obj2 = (i, l)),
where i, k are attributes and j, l nouns. A read F_x(a, n) scores the phrase (attribute a, noun n) against image
x. The crossed difference over the 2x2 grid {i,k} x {j,l} is
    D[F_x] = F_x(i,j) + F_x(k,l) - F_x(i,l) - F_x(k,j)
and the binding interaction of the quadruple is h = (D[F_{x+}] - D[F_{x-}]) / 2 (h > 0: correct binding).
With phrase-additive caption scores this h equals the paper's H contrast.

Checks (each returns measured numbers and `pass`):
  L0  co-location: if every visual token mixes both objects symmetrically, twins coincide and h = 0 for any read.
  P1  linear read o = S q, linear readout: D[F] = w^T S rho (rho = D[q]); additive query -> h = 0 exactly;
      general query -> h = 1/2 w^T dS rho.
  P1b gated linear read (o = (S q) * silu(G t), as in Gated DeltaNet): h != 0 from additive queries
      (second-order route); h = 0 when values carry no content.
  P2  softmax read with additive queries: h != 0; tau -> 0 gives the hard joint-max crossed difference and obeys
      |D[J]| <= min{R(U), R(V)}; tau -> inf gives 0.
  T3  dilution: with N background tokens h = Theta(1/N); with logits scaled by s log N the log-log slope is
      min(0, s * gap - 1); one-cue distractor tokens vs background tokens compared.
  P4  state recency (gated delta rule): background written AFTER the objects scales h by prod(alpha);
      background written BEFORE leaves h unchanged; a softmax read is order invariant.

Usage: python theory_check.py [--out PATH]
"""
import argparse
import json
import os

import numpy as np

ATTR, NOUN = (0, 1), (0, 1)   # grid indices: attribute i=0, k=1; noun j=0, l=1


def crossed(F):
    """F[a][n] over the 2x2 grid -> F(i,j) + F(k,l) - F(i,l) - F(k,j)."""
    return F[0][0] + F[1][1] - F[0][1] - F[1][0]


def silu(x):
    return x / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------------------------------------------
# Toy vision-language world: colour/shape embeddings, object tokens, twins.
# --------------------------------------------------------------------------------------------------------------
class World:
    def __init__(self, seed=0, D=32, dk=32, dv=24, n_tok=3, noise=0.05):
        r = np.random.RandomState(seed)
        self.r = r
        self.col = r.randn(2, D)          # attribute content (i, k)
        self.shp = r.randn(2, D)          # noun content (j, l)
        self.Wk = r.randn(dk, D) / np.sqrt(D)
        self.Wv = r.randn(dv, D) / np.sqrt(D)
        self.Wq = r.randn(dk, D) / np.sqrt(D)   # text word -> query space
        self.G = r.randn(dv, D) / np.sqrt(D)    # text residual -> output gate
        self.w = r.randn(dv)
        self.ta = r.randn(2, D)           # text embedding of attribute words
        self.tn = r.randn(2, D)           # text embedding of noun words
        self.n_tok, self.noise, self.D = n_tok, noise, D
        self.tok_noise = r.randn(2 * n_tok, D) * noise   # fixed per token slot, shared by twins

    def tokens(self, objs, merged=False):
        """objs = [(attr, noun) for obj1, obj2] -> token contents (2*n_tok, D)."""
        f = []
        for o, (a, n) in enumerate(objs):
            for t in range(self.n_tok):
                f.append(self.col[a] + self.shp[n])
        f = np.array(f) + self.tok_noise
        if merged:   # every token holds the mean of both objects: no co-location left
            f = np.repeat(f.mean(0, keepdims=True), len(f), 0)
        return f

    def twins(self, merged=False):
        xp = self.tokens([(0, 0), (1, 1)], merged)
        xm = self.tokens([(1, 0), (0, 1)], merged)
        return xp, xm

    def query(self, a, n, rho_scale=0.0, rho=None):
        q = self.Wq @ (self.ta[a] + self.tn[n])
        if rho is not None:
            q = q + rho_scale * rho[a][n]
        return q

    def text(self, a, n):
        return self.ta[a] + self.tn[n]


def h_of(read, xp, xm):
    Fp = [[read(xp, a, n) for n in NOUN] for a in ATTR]
    Fm = [[read(xm, a, n) for n in NOUN] for a in ATTR]
    return 0.5 * (crossed(Fp) - crossed(Fm)), crossed(Fp), crossed(Fm)


# --------------------------------------------------------------------------------------------------------------
def check_L0(seeds=20):
    worst = 0.0
    for s in range(seeds):
        W = World(seed=s)
        xp, xm = W.twins(merged=True)
        S = lambda f: (W.Wv @ f.T) @ (W.Wk @ f.T).T

        def lin(x, a, n):
            return W.w @ (S(x) @ W.query(a, n))

        def soft(x, a, n):
            K, V = W.Wk @ x.T, W.Wv @ x.T
            lg = W.query(a, n) @ K
            p = np.exp(lg - lg.max()); p /= p.sum()
            return W.w @ (V @ p)
        for rd in (lin, soft):
            worst = max(worst, abs(h_of(rd, xp, xm)[0]))
    return {"max_abs_h_merged": worst, "pass": worst < 1e-10}


def check_P1(seeds=20):
    worst_add, worst_id, ref = 0.0, 0.0, 0.0
    for s in range(seeds):
        W = World(seed=s)
        xp, xm = W.twins()
        S = lambda f: (W.Wv @ f.T) @ (W.Wk @ f.T).T          # linear-attention state sum_p v_p k_p^T
        rho = W.r.randn(2, 2, W.Wq.shape[0])

        def lin(x, a, n, scale=0.0):
            return W.w @ (S(x) @ W.query(a, n, scale, rho))
        h_add = h_of(lin, xp, xm)[0]
        worst_add = max(worst_add, abs(h_add))
        h_gen = h_of(lambda x, a, n: lin(x, a, n, 1.0), xp, xm)[0]
        rho_c = rho[0][0] + rho[1][1] - rho[0][1] - rho[1][0]
        pred = 0.5 * W.w @ ((S(xp) - S(xm)) @ rho_c)
        worst_id = max(worst_id, abs(h_gen - pred))
        ref = max(ref, abs(h_gen))
    return {"max_abs_h_additive": worst_add, "max_identity_error": worst_id, "typical_abs_h_general": ref,
            "pass": worst_add < 1e-9 and worst_id < 1e-9 and ref > 1e-3}


def check_P1b(seeds=20):
    hs, hs_novalue = [], []
    for s in range(seeds):
        W = World(seed=s)
        xp, xm = W.twins()
        S = lambda f, Wv: (Wv @ f.T) @ (W.Wk @ f.T).T

        def gated(x, a, n, Wv=W.Wv):
            o = S(x, Wv) @ W.query(a, n)
            return W.w @ (o * silu(W.G @ W.text(a, n)))
        hs.append(abs(h_of(gated, xp, xm)[0]))
        # content-free values: every token writes the same value vector
        const = lambda x, a, n: W.w @ (((np.ones((W.Wv.shape[0], x.shape[0])) @ (W.Wk @ x.T).T) @ W.query(a, n))
                                       * silu(W.G @ W.text(a, n)))
        hs_novalue.append(abs(h_of(const, xp, xm)[0]))
    return {"median_abs_h_gated": float(np.median(hs)), "min_abs_h_gated": float(np.min(hs)),
            "max_abs_h_content_free_values": float(np.max(hs_novalue)),
            "pass": float(np.min(hs)) > 1e-4 and float(np.max(hs_novalue)) < 1e-8}


def check_P2(seeds=200):
    """Softmax read, additive queries. Match readout E_a[q.k] (-> max_p q.k as tau -> 0)."""
    nonzero, lim_err, bound_viol, inf_slopes = [], 0.0, 0, []
    taus = np.array([1e4, 1e5, 1e6])
    for s in range(seeds):
        W = World(seed=s, n_tok=4, noise=0.3)
        xp, xm = W.twins()

        def match(x, a, n, tau):
            lg = W.query(a, n) @ (W.Wk @ x.T)
            z = lg / tau
            p = np.exp(z - z.max()); p /= p.sum()
            return float(p @ lg)
        nonzero.append(abs(h_of(lambda x, a, n: match(x, a, n, 1.0), xp, xm)[0]))
        # tau -> inf: h -> 0 at rate 1/tau (log-log slope -1)
        h_inf = [h_of(lambda x, a, n, t=t: match(x, a, n, t), xp, xm)[0] for t in taus]
        if min(abs(v) for v in h_inf) > 0:
            inf_slopes.append(slope(taus, h_inf))
        for x in (xp, xm):
            K = W.Wk @ x.T
            U = [W.Wq @ W.ta[a] @ K for a in ATTR]
            V = [W.Wq @ W.tn[n] @ K for n in NOUN]
            J = [[float(np.max(U[a] + V[n])) for n in NOUN] for a in ATTR]
            soft0 = [[match(x, a, n, 1e-4) for n in NOUN] for a in ATTR]
            lim_err = max(lim_err, abs(crossed(soft0) - crossed(J)))
            dU, dV = U[0] - U[1], V[0] - V[1]
            if abs(crossed(J)) > min(np.ptp(dU), np.ptp(dV)) + 1e-9:
                bound_viol += 1
    sl = np.array(inf_slopes)
    return {"median_abs_h_tau1": float(np.median(nonzero)),
            "tau_inf_loglog_slope_median": float(np.median(sl)), "tau_inf_slope_max_dev": float(np.max(np.abs(sl + 1))),
            "max_err_tau0_vs_joint_max": lim_err, "bound_violations": bound_viol, "instances": 2 * seeds,
            "pass": float(np.median(nonzero)) > 1e-3 and lim_err < 1e-3 and bound_viol == 0
                    and float(np.max(np.abs(sl + 1))) < 0.01}


# --------------------------------------------------------------------------------------------------------------
# T3: dilution in the two-region model (scalar logits), computed exactly with grouped counts.
# --------------------------------------------------------------------------------------------------------------
def region_read(groups, scale=1.0):
    """groups: list of (count, logit). Match readout E_a[logit] with softmax over scale*logit."""
    groups = [g for g in groups if g[0] > 0]          # empty groups carry no weight
    n = np.array([g[0] for g in groups], float)
    l = np.array([g[1] for g in groups], float)
    z = np.log(n) + scale * l
    p = np.exp(z - z.max()); p /= p.sum()
    return float(p @ l)


def h_regions(alpha, beta, m, n_bg, scale=1.0, distractor=0):
    """Logit of an object token for query (a, n) = alpha*[attr match] + beta*[noun match]; background 0.
    Optional distractor object (attribute i = 0, noun z not in {j, l}) with `distractor` tokens in both twins."""
    def F(objs, a, n):
        g = [(m, alpha * (objs[0][0] == a) + beta * (objs[0][1] == n)),
             (m, alpha * (objs[1][0] == a) + beta * (objs[1][1] == n)),
             (n_bg, 0.0)]
        if distractor:
            g.append((distractor, alpha * (a == 0)))
        return region_read(g, scale)
    xp, xm = [(0, 0), (1, 1)], [(1, 0), (0, 1)]
    Dp = crossed([[F(xp, a, n) for n in NOUN] for a in ATTR])
    Dm = crossed([[F(xm, a, n) for n in NOUN] for a in ATTR])
    return 0.5 * (Dp - Dm)


def slope(Ns, hs):
    x, y = np.log(Ns), np.log(np.abs(hs))
    return float(np.polyfit(x, y, 1)[0])


def check_T3():
    out = {}
    Ns = np.array([1e4, 3e4, 1e5, 3e5, 1e6])
    alpha, beta, m = 2.0, 2.0, 4
    hs = [h_regions(alpha, beta, m, N) for N in Ns]
    out["fixed_tau_slope"] = slope(Ns, hs)
    out["fixed_tau_h_positive"] = all(h > 0 for h in hs)
    # log-N scaling: logits multiplied by s*log(N); gap = alpha + beta (full match vs background)
    gap = alpha + beta
    scaled = {}
    for sg in (0.5, 0.8, 1.25, 2.0):
        s = sg / gap
        hsN = [h_regions(alpha, beta, m, N, scale=s * np.log(N)) for N in Ns]
        scaled[str(sg)] = {"slope": slope(Ns, hsN), "predicted": min(0.0, sg - 1.0), "h_at_1e6": hsN[-1]}
    out["log_scaling"] = scaled
    hard = h_regions(alpha, beta, m, 0, scale=1e3)   # hard joint selection limit (no background)
    out["hard_limit_h"] = hard
    # distractor vs background: add D tokens of a one-cue distractor vs D more background tokens
    comp = []
    for a_, b_ in [(1.0, 1.0), (2.0, 2.0), (3.0, 1.0), (1.0, 3.0)]:
        base = 2000
        for D in (50, 200, 800):
            hb = h_regions(a_, b_, m, base + D)
            hd = h_regions(a_, b_, m, base, distractor=D)
            comp.append({"alpha": a_, "beta": b_, "D": D, "h_bg": hb, "h_distractor": hd, "ratio": hd / hb})
    out["distractor_vs_background"] = comp
    out["distractor_always_worse"] = all(c["ratio"] < 1.0 for c in comp)
    ok_scaled = all(abs(v["slope"] - v["predicted"]) < 0.1 for v in scaled.values())
    out["pass"] = abs(out["fixed_tau_slope"] + 1.0) < 0.05 and out["fixed_tau_h_positive"] and ok_scaled
    return out


# --------------------------------------------------------------------------------------------------------------
# P4: gated delta rule recency.
# --------------------------------------------------------------------------------------------------------------
def gdn_state(keys, vals, alpha, beta):
    dk, dv = keys.shape[1], vals.shape[1]
    S = np.zeros((dv, dk))
    for k, v, a, b in zip(keys, vals, alpha, beta):
        S = a * S @ (np.eye(dk) - b * np.outer(k, k)) + b * np.outer(v, k)
    return S


def check_P4(seeds=10, L=40, a_bg=0.97):
    ratios_after, pred_after, err_before, order_err = [], [], 0.0, 0.0
    rand_after = []
    for s in range(seeds):
        W = World(seed=s, dk=48)
        xp, xm = W.twins()
        r = W.r
        # object keys/values (keys L2-normalised as in Gated DeltaNet)
        def kv(x):
            K = (W.Wk @ x.T).T
            K = K / np.linalg.norm(K, axis=1, keepdims=True)
            return K, (W.Wv @ x.T).T
        Kp, Vp = kv(xp); Km, Vm = kv(xm)
        span = np.linalg.qr(np.concatenate([Kp, Km]).T)[0]               # object key span
        bk = r.randn(L, W.Wk.shape[0]); bk -= (bk @ span) @ span.T       # background keys orthogonal to it
        bk /= np.linalg.norm(bk, axis=1, keepdims=True)
        bv = r.randn(L, W.Wv.shape[0])
        bk_rand = r.randn(L, W.Wk.shape[0]); bk_rand /= np.linalg.norm(bk_rand, axis=1, keepdims=True)
        nobj = len(Kp)

        def h_for(order, bgk):
            def read_state(K, V):
                if order == "none":
                    keys, vals = K, V
                elif order == "after":
                    keys, vals = np.concatenate([K, bgk]), np.concatenate([V, bv])
                else:
                    keys, vals = np.concatenate([bgk, K]), np.concatenate([bv, V])
                al = np.ones(len(keys)); be = np.full(len(keys), 0.5)
                if order == "after":
                    al[nobj:] = a_bg
                elif order == "before":
                    al[:L] = a_bg
                return gdn_state(keys, vals, al, be)
            Sp, Sm = read_state(Kp, Vp), read_state(Km, Vm)

            def gated(S, a, n):
                return W.w @ ((S @ W.query(a, n)) * silu(W.G @ W.text(a, n)))
            Fp = [[gated(Sp, a, n) for n in NOUN] for a in ATTR]
            Fm = [[gated(Sm, a, n) for n in NOUN] for a in ATTR]
            return 0.5 * (crossed(Fp) - crossed(Fm))
        h0 = h_for("none", bk)
        ratios_after.append(h_for("after", bk) / h0)
        pred_after.append(a_bg ** L)
        rand_after.append(h_for("after", bk_rand) / h0)
        err_before = max(err_before, abs(h_for("before", bk) - h0) / abs(h0))
        # softmax read is invariant to token order (no positional encoding)
        x_all = np.concatenate([xp, r.randn(L, W.D)])
        perm = r.permutation(len(x_all))

        def soft(x):
            lg = W.query(0, 0) @ (W.Wk @ x.T)
            p = np.exp(lg - lg.max()); p /= p.sum()
            return W.w @ ((W.Wv @ x.T) @ p)
        order_err = max(order_err, abs(soft(x_all) - soft(x_all[perm])))
    rel = float(np.max(np.abs(np.array(ratios_after) - np.array(pred_after)) / np.array(pred_after)))
    return {"alpha_bg": a_bg, "L": L, "predicted_ratio_after": a_bg ** L,
            "measured_ratio_after_orthogonal_bg": [float(x) for x in ratios_after],
            "max_rel_err_after": rel, "max_rel_change_before": err_before,
            "ratio_after_random_bg_keys": [float(x) for x in rand_after],
            "softmax_order_invariance_err": order_err,
            "pass": rel < 1e-6 and err_before < 1e-6 and order_err < 1e-12}


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "results", "qwen", "theory_check.json"))
    args = ap.parse_args()
    res = {"L0": check_L0(), "P1": check_P1(), "P1b": check_P1b(), "P2": check_P2(), "T3": check_T3(),
           "P4": check_P4()}
    res["gate/pass"] = all(v["pass"] for v in res.values())
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    for k, v in res.items():
        if k.startswith("gate/"):
            print(f"{k}: {v}")
        else:
            print(f"{k}: pass={v['pass']}")
    print(json.dumps({k: v for k, v in res.items() if k != "T3"}, indent=1, default=float)[:3000])
    t3 = res["T3"]
    print("T3 fixed-tau slope", round(t3["fixed_tau_slope"], 4), "| log-scaling:",
          {k: (round(v["slope"], 3), v["predicted"]) for k, v in t3["log_scaling"].items()},
          "| distractor always worse:", t3["distractor_always_worse"])


if __name__ == "__main__":
    main()
