"""Logic test of u_repair.py on a toy score, without a model: the score-by-score chain rule against joint autograd, and the fit
against the loop of r_repair.py. From the repository root:  uv run python paper_math/experiments/u_test_toy.py"""
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import u_repair as u  # noqa: E402

SHAPE = (18, 17)
gen = torch.Generator().manual_seed(0)


class Toy:
    H = types.SimpleNamespace(device="cpu")
    quad = u.rr.Edit.quad

    def score(self, pr, j, th):
        w, b, q = pr[j]
        return (w * th).sum() + b + (q * th * th).sum() + torch.sin(th.sum() * 0.1)


def item():
    return [[(torch.randn(SHAPE, generator=gen) * .05, torch.randn((), generator=gen) * 3,
              torch.randn(SHAPE, generator=gen) * .05) for _ in (0, 1)] for _ in (0, 1)]


def loss_of(q):
    h, a, b = u.rr.hab(q)
    return torch.nn.functional.softplus(-(h - torch.maximum(a.abs(), b.abs()))) / 8


ed, worst = Toy(), 0.0
for _ in range(20):
    prs, th = item(), torch.rand(SHAPE, generator=gen).requires_grad_(True)
    q, g = u.quad_grad(ed, prs, th)
    joint = ed.quad(prs, th)
    dl = torch.autograd.grad(loss_of(joint), th, retain_graph=True)[0]
    dh = torch.autograd.grad(u.rr.hab(joint)[0], th)[0]
    _, d = u.margin_loss(q, g, 8)
    worst = max(worst, float((dl - d).abs().max()), float((joint.detach() - q).abs().max()),
                float((dh - torch.einsum("ij,ijkl->kl", u.COEF, g)).abs().max()))
print("chain rule against joint autograd, largest difference", worst)
assert worst < 1e-5

data = [(item(), item()) for _ in range(50)]
fit, _ = u.fit_edit(lambda k, th: [u.quad_grad(ed, p, th) for p in data[k]], list(range(50)), SHAPE, 30, 0, lambda s: None)
th = torch.full(SHAPE, .5, requires_grad=True)
opt, rng = torch.optim.Adam([th], lr=.05), np.random.RandomState(0)
for _ in range(30):
    opt.zero_grad()
    for k in rng.choice(50, 8, replace=False):
        for p in data[k]:
            loss_of(ed.quad(p, th)).backward()
    opt.step()
    with torch.no_grad():
        th.clamp_(0, 1)
diff = float((th - fit).abs().max())
print("fit against the r_repair loop, largest difference", diff)
assert diff < 1e-3
print("OK")
