"""R5 (math paper): is there an edit of the inherited state that removes the harm and keeps the separation?
Pre-registration: README.md, section "R5 repair". Theory: BindingTheory/Repair.lean (`repair_alternative_single`).

The second image's block starts from S(theta) = S_first + theta * (S0 - S_first): theta in [0, 1] per DeltaNet head for
the recurrent matrix (18 x 16) and per DeltaNet layer for the conv buffer (18), 306 numbers. 0 = usual, 1 = rewind.
Arms (W1): harm (unrelated O, then T; question about the last image), sep (T, then its twin; about the first image =
recall), pair (twin, then T; about the last image), alone (T only, pair wording). Quadruples as in T2.

Stage 1, dev 2100-2149: gradients at theta = 0 of H_harm and H_sep per scene (autograd through the block and the
question); LP: max g_harm.d, g_sep.d >= 0, 0 <= d <= 1; cross-fit on scene halves; and a fitted edit (Adam, projected
on [0, 1], start 0.5) that minimises softplus(-margin) summed over the two arms, margin = H - max(|A|, |B|).
Stage 2, test 3600-3699: usual, rw, early (layers 0-7), each early DeltaNet layer alone, early without each layer, the
LP edit at t = 0.25, 0.5, 1, and the fitted edit; all arms. Rules are in `rules` below.
"""
import argparse
import collections
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code", "qwen"))
sys.path.insert(0, os.path.join(ROOT, "code"))
import transformers.models.qwen3_5.modeling_qwen3_5 as mq  # noqa: E402

_chunk = mq.torch_chunk_gated_delta_rule


def _safe_chunk(*a, initial_state=None, **k):  # the cache overwrites its state in place; autograd needs its own copy
    return _chunk(*a, initial_state=None if initial_state is None else initial_state.clone(), **k)


mq.torch_chunk_gated_delta_rule = _safe_chunk
import harness as hz  # noqa: E402
import scenes  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import C0, WORD, Probe, describe, encode  # noqa: E402
from metrics import boot, contrasts  # noqa: E402
from r_battery import get_gdn, set_gdn  # noqa: E402

EARLY = (0, 1, 2, 4, 5, 6)
FD_STEPS = (0.04, 0.02, 0.01, 0.005)


class Edit:
    def __init__(self, H, R, P):
        self.H, self.R, self.P = H, R, P
        self.lin = [i for i, t in enumerate(H.layer_types) if t == "linear_attention"]

    def prepare(self, imgs, feats, word, caps2):
        """Everything of one layout that does not depend on theta."""
        encs = [encode(self.H, imgs, word.format(c=c), False) for c in caps2]
        g = self.P.layout(encs[0])
        E = [self.H.embed(e, feats) for e in encs]
        S0 = self.R.run(None, *E[0], 0, C0)[0]
        A = self.R.run(copy.deepcopy(S0), *E[0], C0, g["lq"])[0]
        return {"E": E, "A": A, "s": g["s_q"], "S0": [tuple(x.clone() for x in get_gdn(S0, i)) for i in self.lin],
                "SP": [tuple(x.clone() for x in get_gdn(A, i)) for i in self.lin]}

    def score(self, pr, j, theta):
        """yes-minus-no logit of text j (a tensor); theta (18, 17): 16 heads, then the conv buffer."""
        c = copy.deepcopy(pr["A"])
        for li, i in enumerate(self.lin):
            (Z, cz), (S, cs) = pr["S0"][li], pr["SP"][li]
            set_gdn(c, i, rec=S + theta[li, :-1].view(1, -1, 1, 1) * (Z - S), conv=cs + theta[li, -1] * (cz - cs))
        emb, pos = pr["E"][j]
        s = pr["s"]
        l = self.H.model(inputs_embeds=emb[:, s:], position_ids=pos[:, :, s:], cache=c, use_cache=True,
                         logits_to_keep=1).logits[0, -1].float()
        return l[self.H.yes] - l[self.H.no]

    def quad(self, prs, theta):
        """2 x 2 tensor of scores; prs[x] holds texts (caption x, caption 1-x)."""
        r = [[self.score(prs[x], 0, theta), self.score(prs[x], 1, theta)] for x in (0, 1)]
        return torch.stack([torch.stack([r[0][0], r[0][1]]), torch.stack([r[1][1], r[1][0]])])


def hab(q):
    a, b, c, d = q[0, 0], q[0, 1], q[1, 0], q[1, 1]
    return (a - b - c + d) / 2, (a + b - c - d) / 2, (a - b + c - d) / 2


def solve_lp(gh, gs):
    from scipy.optimize import linprog
    r = linprog(-gh, A_ub=-gs[None], b_ub=[0.0], bounds=(0, 1), method="highs")
    assert r.status == 0, r.message
    return r.x


def certificate(gh, gs):
    """Smallest max(0, max_i (g_harm + mu g_sep)_i) over mu >= 0; 0 iff no first-order repair exists (Repair.lean)."""
    from scipy.optimize import linprog
    n = len(gh)
    r = linprog([0.0, 1.0], A_ub=np.c_[gs, -np.ones(n)], b_ub=-gh, bounds=[(0, None), (0, None)], method="highs")
    return {"mu": float(r.x[0]), "max_violation": float(r.x[1])}


def rules(S):
    """R5 rules on the test scores {arm|condition: n x 2 x 2}."""
    H = lambda k: contrasts(S[k])[0]  # noqa: E731

    def st(k):
        h, a, b = contrasts(S[k])
        return (h > np.maximum(np.abs(a), np.abs(b))).astype(float)
    out = {"harm": boot(lambda a, u: np.mean(a - u), H("alone"), H("harm|usual"))}
    conds = [k.split("|")[1] for k in S if k.startswith("harm|") and k != "harm|usual"]
    for c in conds:
        rho = boot(lambda x, u, a: np.mean(x - u) / np.mean(a - u), H(f"harm|{c}"), H("harm|usual"), H("alone"))
        cost = boot(lambda u, x: np.mean(u - x), st("sep|usual"), st(f"sep|{c}"))
        out[c] = {"rho": rho, "cost": cost, "strict_harm": float(st(f"harm|{c}").mean()),
                  "strict_sep": float(st(f"sep|{c}").mean()), "strict_pair": float(st(f"pair|{c}").mean()),
                  "H_sep": float(H(f"sep|{c}").mean()),
                  "repair": bool(rho[0] >= 0.5 and rho[1] >= 0.25 and cost[0] <= 0.10 and cost[2] <= 0.20)}
    out["usual"] = {"strict_alone": float(st("alone").mean()), "strict_harm": float(st("harm|usual").mean()),
                    "strict_sep": float(st("sep|usual").mean()), "strict_pair": float(st("pair|usual").mean())}
    out["informative"] = bool(out["harm"][1] > 0)
    out["any_repair"] = [c for c in conds if out[c]["repair"]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-dev", type=int, default=50)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--smoke", action="store_true", help="dev scenes 2000-2001 only; checks and timing, no score")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H = hz.Harness("Qwen/Qwen3.5-0.8B", "float32", a.device)
    H.model.requires_grad_(False)
    P = Probe(H, Runner(H))
    ed = Edit(H, P.R, P)
    dev_ids = list(range(2100, 2100 + a.n_dev))
    test_ids = list(range(3600, 3600 + a.n_test))
    if a.smoke:
        dev_ids, test_ids, a.steps = [2000, 2001], [], 2
    nl = len(ed.lin)
    im0 = scenes.images(scenes.scene(dev_ids[0]))[0]
    e0 = encode(H, [im0], WORD["pair"]["W1"].format(c="x"), False)
    nh = get_gdn(P.R.run(None, *H.embed(e0, [H.features([im0])[0]]), 0, C0)[0], ed.lin[0])[0].shape[1]
    shape = (nl, nh + 1)
    zero, one = (torch.full(shape, v, device=H.device) for v in (0.0, 1.0))
    sha = {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
           for f in ("r_repair.py", "r_battery.py", "README.md")}
    t0 = time.time()

    @torch.no_grad()
    def load(sid, nxt, arms):
        sc = scenes.scene(sid)
        ims = scenes.images(sc)
        caps = [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
        tf = [H.features([im])[0] for im in ims]
        o = scenes.images(scenes.scene(nxt))[0]
        fo = H.features([o])[0]
        out = {}
        for arm in arms:
            out[arm] = []
            for x in (0, 1):
                im, ft, w = {"harm": ([o, ims[x]], [fo, tf[x]], "pair"),
                             "sep": ([ims[x], ims[1 - x]], [tf[x], tf[1 - x]], "recall"),
                             "pair": ([ims[1 - x], ims[x]], [tf[1 - x], tf[x]], "pair")}[arm]
                out[arm].append(ed.prepare(im, ft, WORD[w]["W1"], (caps[x], caps[1 - x])))
        al = [P.single([encode(H, [ims[x]], WORD["pair"]["W1"].format(c=c), False) for c in (caps[x], caps[1 - x])],
                       [tf[x]]) for x in (0, 1)]
        return out, [[al[0][0], al[0][1]], [al[1][1], al[1][0]]]

    # ---- stage 1: gradients at theta = 0 ----
    G = {"harm": [], "sep": []}
    checks = {}
    for k, sid in enumerate(dev_ids):
        prs, _ = load(sid, dev_ids[(k + 1) % len(dev_ids)], ("harm", "sep"))
        for arm in G:
            th = zero.clone().requires_grad_(True)
            h = hab(ed.quad(prs[arm], th))[0]
            G[arm].append(torch.autograd.grad(h, th)[0].cpu().double().numpy().ravel())
            if k < 2:  # gradient check (README, "R5 addendum 1"), and theta = 0 / 1 against the T2 code path
                with torch.no_grad():
                    rnd = torch.as_tensor(np.random.RandomState(7).rand(*shape), dtype=torch.float32, device=H.device)
                    for nm, v in (("ones", one), ("rand", rnd)):
                        ag = float(G[arm][-1] @ v.cpu().double().numpy().ravel())
                        cd = {e: float(hab(ed.quad(prs[arm], v * e))[0] - hab(ed.quad(prs[arm], v * -e))[0]) / (2 * e)
                              for e in FD_STEPS}
                        fd = (4 * cd[0.005] - cd[0.01]) / 3
                        checks[f"grad_{arm}_{nm}_{k}"] = {
                            "autograd": ag, "finite_diff": fd, "rel": abs(ag - fd) / max(abs(fd), 1e-6),
                            "rel_by_step": {str(e): abs(ag - c) / max(abs(c), 1e-6) for e, c in cd.items()}}
                    pr = prs[arm][0]
                    for nm, th_, src in (("usual", zero, pr["A"]), ("rw", one, None)):
                        if src is None:
                            src = copy.deepcopy(pr["A"])
                            for li, i in enumerate(ed.lin):
                                set_gdn(src, i, *(x.clone() for x in pr["S0"][li]))
                        ref = P.R.run(copy.deepcopy(src), *pr["E"][0], pr["s"], pr["E"][0][0].shape[1], logits=True)[1]
                        checks[f"path_{arm}_{nm}_{k}"] = abs(ref - float(ed.score(pr, 0, th_)))
        if k == 1:
            checks["ok"] = bool(all(v["rel"] <= 0.05 if isinstance(v, dict) else v <= 1e-3 for v in checks.values()))
            print("checks", json.dumps({q: {"rel": v["rel"], "rel_by_step": v["rel_by_step"]} if isinstance(v, dict)
                                        else v for q, v in checks.items()}), flush=True)
        print(f"grad {k + 1}/{len(dev_ids)} {time.time() - t0:.0f}s", flush=True)
    G = {k: np.stack(v) for k, v in G.items()}
    gh, gs = G["harm"].mean(0), G["sep"].mean(0)
    d_lp = solve_lp(gh, gs)
    cf = {"harm": [], "sep": []}  # cross-fit: direction from one half, first-order effect on the other
    idx = np.arange(len(dev_ids))
    for fit, ev in ((idx % 2 == 0, idx % 2 == 1), (idx % 2 == 1, idx % 2 == 0)):
        d = solve_lp(G["harm"][fit].mean(0), G["sep"][fit].mean(0))
        cf["harm"] += (G["harm"][ev] @ d).tolist()
        cf["sep"] += (G["sep"][ev] @ d).tolist()
    # ---- stage 1: fitted edit ----
    th = torch.full(shape, 0.5, device=H.device, requires_grad=True)
    opt = torch.optim.Adam([th], lr=0.05)
    rng = np.random.RandomState(0)
    hist = []
    for step in range(a.steps):
        opt.zero_grad()
        tot = 0.0
        for k in rng.choice(len(dev_ids), min(8, len(dev_ids)), replace=False):
            prs, _ = load(dev_ids[k], dev_ids[(k + 1) % len(dev_ids)], ("harm", "sep"))
            for arm in ("harm", "sep"):
                h, A_, B_ = hab(ed.quad(prs[arm], th))
                loss = torch.nn.functional.softplus(-(h - torch.maximum(A_.abs(), B_.abs()))) / 8
                loss.backward()
                tot += float(loss.detach())
        opt.step()
        with torch.no_grad():
            th.clamp_(0, 1)
        hist.append(tot)
        if step % 10 == 0:
            print(f"fit step {step} {time.time() - t0:.0f}s", flush=True)
    d_fit = th.detach()
    if a.smoke:
        print(json.dumps({"finite": bool(np.isfinite(gh).all() and np.isfinite(gs).all() and np.isfinite(hist).all()),
                          "shape": list(shape), "seconds": time.time() - t0}))
        return
    # ---- stage 2: test scenes ----
    lp = torch.as_tensor(d_lp.reshape(shape), dtype=torch.float32, device=H.device)

    def layers(ls):
        t = zero.clone()
        for li, i in enumerate(ed.lin):
            if i in ls:
                t[li] = 1.0
        return t
    cond = {"usual": zero, "rw": one, "early": layers(EARLY)}
    cond.update({f"only{i}": layers((i,)) for i in EARLY})
    cond.update({f"early_not{i}": layers([j for j in EARLY if j != i]) for i in EARLY})
    cond.update({"lp25": lp * 0.25, "lp50": lp * 0.5, "lp100": lp, "fit": d_fit})
    S = collections.defaultdict(list)
    for k, sid in enumerate(test_ids):
        prs, al = load(sid, test_ids[(k + 1) % len(test_ids)], ("harm", "sep", "pair"))
        S["alone"].append(al)
        with torch.no_grad():
            for arm in prs:
                for c, t in cond.items():
                    S[f"{arm}|{c}"].append(ed.quad(prs[arm], t).cpu().double().numpy().tolist())
        print(f"test {k + 1}/{len(test_ids)} {time.time() - t0:.0f}s", flush=True)
    S = {k: np.asarray(v) for k, v in S.items()}
    res = {"model": "Qwen/Qwen3.5-0.8B", "dev_ids": dev_ids, "test_ids": test_ids, "deltanet_layers": ed.lin,
           "sha256": sha, "checks": checks, "timing_s": time.time() - t0,
           "first_order": {"g_harm": gh.tolist(), "g_sep": gs.tolist(),
                           "cos": float(gh @ gs / np.linalg.norm(gh) / np.linalg.norm(gs)),
                           "lp_direction": d_lp.tolist(), "lp_value_in_sample": float(gh @ d_lp),
                           "certificate": certificate(gh, gs),
                           "crossfit_harm": boot(np.mean, cf["harm"]), "crossfit_sep": boot(np.mean, cf["sep"])},
           "fit": {"theta": d_fit.cpu().tolist(), "loss": hist}, "rules": rules(S),
           "describe": {k: describe(v) for k, v in S.items()}, "scores": {k: v.tolist() for k, v in S.items()}}
    json.dump(res, open(os.path.join(a.out, "r5_summary.json"), "w"), indent=1, default=hz.jsonable)
    print("done", flush=True)


if __name__ == "__main__":
    main()
