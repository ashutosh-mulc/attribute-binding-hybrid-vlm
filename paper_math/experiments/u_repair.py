"""U battery (math paper): does the repair of R5 exist in the 2B model? Pre-registration: README.md, section "U battery".

Fits an edit of the inherited state on dev scenes 2100-2149 with the procedure and the hyperparameters of R5
(r_repair.py), then judges it against the controls of the S repair (s_battery.py, REPAIR) on scenes 4600-4799, which no
experiment has used. theta has the same shape as at 0.8B (18 DeltaNet layers x (16 heads + conv buffer)), so the frozen
0.8B edit (s_theta.json) is also tried at 2B ("fit08"). Rules: u_rules.py.

One difference from r_repair.py, for memory only: the gradient of each of the four scores of a quadruple is taken by
itself and the chain rule through H and the margin is applied afterwards. The value is the same.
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
for p in (os.path.join(ROOT, "code"), os.path.join(ROOT, "code", "qwen"), HERE):
    sys.path.insert(0, p)
import r_repair as rr  # noqa: E402  (first: it wraps the kernel so that an edited state is never overwritten in place)
import harness as hz  # noqa: E402
import scenes  # noqa: E402
from g5 import Runner  # noqa: E402
from g10 import C0, WORD, Probe, describe, encode  # noqa: E402
from metrics import boot  # noqa: E402
from r_battery import get_gdn, set_gdn  # noqa: E402
from s_battery import REPAIR, W3, make_thetas  # noqa: E402

DEV = list(range(2100, 2150))
FRESH = list(range(4600, 4800))
NAMES = REPAIR + ["early", "fit08"]
COEF = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])  # H = (a - b - c + d) / 2


def quad_grad(ed, prs, theta):
    """Scores of a quadruple (2 x 2) and the gradient of each in theta (2 x 2 x shape), one backward pass per score."""
    q, g = torch.zeros(2, 2), torch.zeros(2, 2, *theta.shape)
    for x in (0, 1):
        for j in (0, 1):
            th = theta.detach().clone().requires_grad_(True)
            s = ed.score(prs[x], j, th)
            col = x if j == 0 else 1 - x  # text 0 of x is caption x (true), text 1 is the other caption
            q[x, col], g[x, col] = float(s.detach()), torch.autograd.grad(s, th)[0].cpu()
    return q, g


def margin_loss(q, g, batch):
    """softplus(-(H - max(|A|, |B|))) / batch and its gradient in theta."""
    q = q.clone().requires_grad_(True)
    h, a, b = rr.hab(q)
    loss = torch.nn.functional.softplus(-(h - torch.maximum(a.abs(), b.abs()))) / batch
    loss.backward()
    return float(loss.detach()), torch.einsum("ij,ijkl->kl", q.grad, g)


def fit_edit(grad_of, ids, shape, steps, seed, log=print):
    """Projected Adam of r_repair.py (lr 0.05, start 0.5, batches of 8 scenes). grad_of(k, theta) -> [(q, g)]."""
    th = torch.full(shape, 0.5, requires_grad=True)
    opt, rng, hist = torch.optim.Adam([th], lr=0.05), np.random.RandomState(seed), []
    for step in range(steps):
        opt.zero_grad()
        tot, grad = 0.0, torch.zeros(shape)
        for k in rng.choice(len(ids), min(8, len(ids)), replace=False):
            for q, g in grad_of(k, th.detach()):
                l, d = margin_loss(q, g, 8)
                tot, grad = tot + l, grad + d
        th.grad = grad
        opt.step()
        with torch.no_grad():
            th.clamp_(0, 1)
        hist.append(tot)
        if step % 10 == 0:
            log(f"fit step {step}")
    return th.detach(), hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--n-test", type=int, default=len(FRESH))
    ap.add_argument("--fit-seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="scenes 2000-2001; checks, timing and memory, no score printed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev, test = ([2000, 2001], [2000, 2001]) if a.smoke else (DEV, FRESH[:a.n_test])
    steps = 2 if a.smoke else a.steps
    H = hz.Harness(a.model, "float32", a.device)
    H.model.requires_grad_(False)
    P = Probe(H, Runner(H))
    ed = rr.Edit(H, P.R, P)
    t0 = time.time()

    def log(s):
        print(f"{s}  {time.time() - t0:.0f}s", flush=True)

    @torch.no_grad()
    def load(ids, k, arms, words=("W1",)):
        sc = scenes.scene(ids[k])
        ims, caps = scenes.images(sc), [scenes.caption(sc["objs"]), scenes.caption(sc["swap"])]
        tf = [H.features([im])[0] for im in ims]
        o = scenes.images(scenes.scene(ids[(k + 1) % len(ids)]))[0]
        fo = H.features([o])[0]
        tm = {"W1": {q: WORD[q]["W1"] for q in ("recall", "pair")}, "W3": W3}
        prs, alone = {}, {}
        for w in words:
            for arm in arms:
                prs[arm, w] = []
                for x in (0, 1):
                    im, ft, q = {"harm": ([o, ims[x]], [fo, tf[x]], "pair"),
                                 "recall": ([ims[x], ims[1 - x]], [tf[x], tf[1 - x]], "recall"),
                                 "pair": ([ims[1 - x], ims[x]], [tf[1 - x], tf[x]], "pair")}[arm]
                    prs[arm, w].append(ed.prepare(im, ft, tm[w][q], (caps[x], caps[1 - x])))
            al = [P.single([encode(H, [ims[x]], tm[w]["pair"].format(c=c), False) for c in (caps[x], caps[1 - x])],
                           [tf[x]]) for x in (0, 1)]
            alone[w] = [[float(al[0][0]), float(al[0][1])], [float(al[1][1]), float(al[1][0])]]
        return prs, alone

    pr0 = load(dev, 0, ("harm",))[0]["harm", "W1"][0]
    shape = (len(ed.lin), pr0["SP"][0][0].shape[1] + 1)
    zero, one = (torch.full(shape, v, device=H.device) for v in (0.0, 1.0))
    th08 = json.load(open(os.path.join(HERE, "s_theta.json")))
    assert ed.lin == th08["deltanet_layers"] and np.asarray(th08["fit"]).shape == shape, (ed.lin, shape)

    # ---- stage 1: gradients at theta = 0, first-order direction, certificate ----
    G, checks = {"harm": [], "recall": []}, {}
    for k in range(len(dev)):
        prs, _ = load(dev, k, ("harm", "recall"))
        for arm in G:
            pq = prs[arm, "W1"]
            _, g = quad_grad(ed, pq, zero)
            G[arm].append(torch.einsum("ij,ijkl->kl", COEF, g).double().numpy().ravel())
            if k < 2:
                with torch.no_grad():
                    rnd = torch.as_tensor(np.random.RandomState(7).rand(*shape), dtype=torch.float32, device=H.device)
                    for nm, v in (("ones", one), ("rand", rnd)):
                        ag = float(G[arm][-1] @ v.cpu().double().numpy().ravel())
                        cd = {e: float(rr.hab(ed.quad(pq, v * e))[0] - rr.hab(ed.quad(pq, v * -e))[0]) / (2 * e)
                              for e in rr.FD_STEPS}
                        fd = (4 * cd[0.005] - cd[0.01]) / 3
                        checks[f"grad_{arm}_{nm}_{k}"] = {
                            "autograd": ag, "finite_diff": fd, "rel": abs(ag - fd) / max(abs(fd), 1e-6),
                            "rel_by_step": {str(e): abs(ag - c) / max(abs(c), 1e-6) for e, c in cd.items()}}
                    pr = pq[0]
                    rew = copy.deepcopy(pr["A"])
                    for li, i in enumerate(ed.lin):
                        set_gdn(rew, i, *(x.clone() for x in pr["S0"][li]))
                    for nm, th_, src in (("usual", zero, pr["A"]), ("rw", one, rew)):
                        ref = P.R.run(copy.deepcopy(src), *pr["E"][0], pr["s"], pr["E"][0][0].shape[1], logits=True)[1]
                        checks[f"path_{arm}_{nm}_{k}"] = abs(ref - float(ed.score(pr, 0, th_)))
        if k == 1:
            grad_ok = bool(all(v["rel"] <= 0.05 for v in checks.values() if isinstance(v, dict)))
            path_ok = bool(all(v <= 1e-3 for v in checks.values() if not isinstance(v, dict)))
            print("checks", json.dumps({"grad_ok": grad_ok, "path_ok": path_ok, **{
                q: v["rel_by_step"] | {"rel": v["rel"]} if isinstance(v, dict) else v for q, v in checks.items()}}),
                flush=True)
            assert path_ok, "the edit at theta = 0 or 1 does not reproduce the usual or the rewound pass"
        if k < 2 or k % 10 == 9:
            log(f"grad {k + 1}/{len(dev)}")
    G = {q: np.stack(v) for q, v in G.items()}
    gh, gs = G["harm"].mean(0), G["recall"].mean(0)
    lp = rr.solve_lp(gh, gs)
    cf, idx = {"harm": [], "recall": []}, np.arange(len(dev))
    for h in (0, 1):  # direction from one half of the scenes, first-order effect on the other half
        d = rr.solve_lp(G["harm"][idx % 2 == h].mean(0), G["recall"][idx % 2 == h].mean(0))
        for arm in cf:
            cf[arm] += (G[arm][idx % 2 != h] @ d).tolist()

    # ---- stage 1: fitted edit ----
    def grad_of(k, th):
        prs, _ = load(dev, k, ("harm", "recall"))
        return [quad_grad(ed, prs[arm, "W1"], th.to(H.device)) for arm in ("harm", "recall")]
    fit, hist = fit_edit(grad_of, dev, shape, steps, a.fit_seed, log)

    def sha(f):
        return hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
    res = {"model": a.model, "dtype": "float32", "fit_seed": a.fit_seed, "steps": steps, "dev_ids": dev, "ids": test,
           "names": NAMES, "deltanet_layers": ed.lin, "checks": checks, "grad_ok": grad_ok, "path_ok": path_ok,
           "env": hz.env_info(os.path.join(ROOT, "code", "qwen", "g10.py")),
           "sha256": {f: sha(f) for f in ("u_repair.py", "u_rules.py", "r_repair.py", "s_battery.py", "s_rules.py",
                                          "s_theta.json", "README.md")},
           "first_order": {"g_harm": gh.tolist(), "g_recall": gs.tolist(),
                           "cos": float(gh @ gs / np.linalg.norm(gh) / np.linalg.norm(gs)),
                           "certificate": rr.certificate(gh, gs), "lp_value_in_sample": float(gh @ lp),
                           "crossfit_harm": boot(np.mean, cf["harm"]), "crossfit_recall": boot(np.mean, cf["recall"])},
           "fit": fit.tolist(), "lp": lp.tolist(), "loss": hist}
    path = os.path.join(a.out, "u_stage1.json")  # kept if the session is cut during stage 2; make_thetas reads it
    json.dump(res, open(path, "w"), default=hz.jsonable)
    log("stage 1 saved")

    # ---- stage 2: fresh scenes ----
    th = make_thetas(path, shape, H.device)
    th["early"] = zero.clone()
    th["early"][[li for li, i in enumerate(ed.lin) if i in rr.EARLY]] = 1.0
    th["fit08"] = torch.as_tensor(np.asarray(th08["fit"], np.float32), device=H.device)
    assert set(th) == set(NAMES)
    S = collections.defaultdict(list)
    for k in range(len(test)):
        prs, al = load(test, k, ("harm", "recall", "pair"), ("W1", "W3"))
        for w, v in al.items():
            S[f"alone|{w}"].append(v)
        with torch.no_grad():
            for (arm, w), pq in prs.items():
                for n in NAMES:
                    S[f"{arm}|{w}|{n}"].append(ed.quad(pq, th[n]).cpu().double().numpy().tolist())
        if k < 2 or k % 10 == 9:
            log(f"test {k + 1}/{len(test)}")
        if k % 50 == 49:
            json.dump(S, open(os.path.join(a.out, "u_partial.json"), "w"))
    res["finite"] = bool(all(np.isfinite(np.asarray(v)).all() for v in S.values()) and np.isfinite(hist).all())
    res["timing_s"] = time.time() - t0
    if a.smoke:
        os.remove(path)
        print(json.dumps({"finite": res["finite"], "grad_ok": grad_ok, "path_ok": path_ok, "cells": len(S),
                          "shape": list(shape), "seconds": res["timing_s"],
                          "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if a.device == "cuda" else None}))
        return
    res["scores"] = dict(S)
    res["describe"] = {k: describe(np.asarray(v)) for k, v in S.items()}
    json.dump(res, open(os.path.join(a.out, "u_summary.json"), "w"), default=hz.jsonable)
    print("done", a.out, flush=True)


if __name__ == "__main__":
    main()
