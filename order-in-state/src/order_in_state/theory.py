"""Exact statements about order in a gated delta-rule state, checked on real captured updates.

Notation for one head, keys k_i of unit norm, segment X with decay a_X = prod a_i:
    P_X(S)  = a_X T_X S      T_X = product of (I - b_i k_i k_i^T)
    S after X, from S0 = P_X(S0) + Q_X
See DESIGN.md for the proofs.
"""
from __future__ import annotations

import torch

from .gdn import rule
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm


def fro(x):
    return x.float().pow(2).sum((-1, -2)).sqrt()


def erase_only(M, ops):
    q, k, v, g, b = ops
    return rule(q, k, torch.zeros_like(v), torch.zeros_like(g), b, M)[1]


def order_decomposition(S0, A, B):
    """Split S(A then B) - S(B then A), with A's and B's updates held fixed, into three exact parts."""
    QA, QB = rule(*A)[1], rule(*B)[1]
    aA, aB = (x[3].float().sum(1).exp()[..., None, None] for x in (A, B))        # (batch, head, 1, 1)
    S0 = torch.zeros_like(QA) if S0 is None else S0.to(QA)
    AB, BA = rule(*B, rule(*A, S0)[1])[1], rule(*A, rule(*B, S0)[1])[1]
    fade = -(1 - aB) * QA + (1 - aA) * QB
    erase = -aB * (QA - erase_only(QA, B)) + aA * (QB - erase_only(QB, A))
    prefix = aA * aB * (erase_only(erase_only(S0, A), B) - erase_only(erase_only(S0, B), A))
    total = AB - BA
    scale = fro(AB) + fro(BA)
    return dict(
        total=fro(total) / scale, fade=fro(fade) / scale, erase=fro(erase) / scale, prefix=fro(prefix) / scale,
        residual=fro(total - fade - erase - prefix) / scale,
        kept=aB[..., 0, 0],
        leak=1 - (fro(erase_only(QA, B)) / fro(QA).clamp_min(1e-20)) ** 2,       # share of A overwritten by B
    )


def leakage_identity(QA, B):
    """||Q||^2 - ||T_B Q||^2 = sum_i b_i (2 - b_i) ||leak_i||^2,  leak_i = what key i reads from A's memory.

    Left: memory of A destroyed by B's overwriting. Right: memory of A leaking into B's writes.
    """
    _, k, _, _, b = B
    k = l2norm(k.transpose(1, 2).float(), eps=1e-6)
    b = b.transpose(1, 2).float()
    k = k.repeat_interleave(QA.shape[1] // k.shape[1], dim=1)          # larger models share one key head between value heads
    M, rhs = QA.double(), 0.0
    for i in range(k.shape[2]):
        ki, bi = k[:, :, i].double(), b[:, :, i].double()
        ki = ki / ki.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        leak = torch.einsum("bhk,bhkv->bhv", ki, M)
        rhs = rhs + bi * (2 - bi) * leak.pow(2).sum(-1)
        M = M - bi[..., None, None] * torch.einsum("bhk,bhv->bhkv", ki, leak)
    lhs = QA.double().pow(2).sum((-1, -2)) - M.pow(2).sum((-1, -2))
    return lhs, rhs
