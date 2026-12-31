"""Gated DeltaNet with exact, editable routes for inherited memory.

A Gated DeltaNet head keeps S (d_k x d_v). Token t does
    S <- a_t S ;  S <- S + b_t k_t (v_t - S^T k_t)^T ;  o_t = S^T q_t
which is affine in S. So while segment B (say image 2) is being read, the state is always
    S_t = own_t + inherited_t
where own_t is what B would have written from an empty state, and inherited_t is what is left of
everything before B. `own` never depends on the past, so any trace of ORDER lives in `inherited`,
which reaches the future through three routes only:
    read  - B's tokens read the inherited memory (they get "marked" as coming later). Switched off, B reads the
            state from before the inputs began (after the chat prefix), exactly what the first input reads.
            The width-4 convolution also carries three tokens over the border; it is switched together with the matrix.
    erase - B's keys overwrite inherited memory where the keys overlap
    fade  - B's decay gates shrink inherited memory as a whole
Each route can be switched off exactly. No rank, threshold or direction has to be chosen.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as M


def rule(q, k, v, g, b, S=None):
    """Reference chunked gated delta rule. Shapes: q,k,v (B,L,H,D); g,b (B,L,H). Returns (out, S)."""
    return M.torch_chunk_gated_delta_rule(
        q, k, v, g=g, beta=b, initial_state=S, output_final_state=True, use_qk_l2norm_in_kernel=True
    )


@dataclass(frozen=True)
class Edit:
    """What happens to inherited memory while one segment is being read."""
    read: bool = True          # False = read from the state before the first input, like the first input does
    erase: float = 1.0         # 1 = normal, 0 = inherited memory cannot be overwritten
    fade: float = 1.0          # 1 = normal, 0 = inherited memory does not decay
    gain: float = 1.0          # strength of the inherited memory that is carried on (not of the reads)
    donor_read: str | None = None   # name of a captured state to read from instead of the real one
    donor_end: str | None = None    # name of a captured state to continue from after the segment
    restart: str | None = None      # name of a captured state that replaces the inherited one altogether


@dataclass
class Plan:
    """bounds: segment edges, identical for every row of the batch, e.g. [0, img1, img2, suffix, L]."""
    bounds: list[int]
    edits: dict[int, Edit] = field(default_factory=dict)      # segment index -> Edit
    layers: set[int] | None = None                            # None = every recurrent layer
    donor: dict | None = None                                 # (layer, name) -> state
    capture_states: dict | None = None                        # filled with (layer, "start3") -> state
    keep: tuple | None = None                                 # names of the states to capture; None = all (heavy)
    capture_ops: dict | None = None                           # filled with (layer, seg) -> (q,k,v,g,b)


_PLAN: Plan | None = None


@contextmanager
def use_plan(plan: Plan | None):
    global _PLAN
    old, _PLAN = _PLAN, plan
    try:
        yield
    finally:
        _PLAN = old


def _reads_from(ed: Edit | None):
    """Name of the state whose reads and convolution context replace the real ones, or None."""
    return None if ed is None else ed.restart or ed.donor_read or (None if ed.read else "start1")


def _state(plan: Plan, layer: int, name: str, seen: dict):
    """A captured state: from the donor run if there is one, otherwise from earlier in this very pass."""
    if plan.donor is not None and (layer, name) in plan.donor:
        return plan.donor[layer, name]
    return seen[name]


def _fit(x, like):
    """A state borrowed from one fixed input serves every row of the batch."""
    return x if x.shape[0] == like.shape[0] else x.expand(like.shape[0], *x.shape[1:])


def run_segments(q, k, v, g, b, plan: Plan, layer: int):
    outs, S, seen = [], None, {}
    active = plan.layers is None or layer in plan.layers
    for i, (s, e) in enumerate(zip(plan.bounds[:-1], plan.bounds[1:])):
        seen[f"start{i}"] = S
        if e <= s:
            continue
        ops = tuple(x[:, s:e] for x in (q, k, v, g, b))
        if plan.capture_ops is not None:
            plan.capture_ops[layer, i] = tuple(x.detach() for x in ops)
        ed = plan.edits.get(i) if active else None
        if ed is None or S is None:
            out, S = rule(*ops, S)
        elif ed.restart is not None:
            out, S = rule(*ops, _fit(_state(plan, layer, ed.restart, seen), S))
        else:
            qq, kk, vv, gg, bb = ops
            own_out, own_S = rule(qq, kk, vv, gg, bb, None)
            # Inherited memory evolves with v = 0; b = 0 removes overwriting, g = 0 removes decay.
            inh_out, inh_S = rule(qq, kk, torch.zeros_like(vv), gg * ed.fade, bb * ed.erase, S)
            src = _reads_from(ed)
            if src is not None:
                inh_out, _ = rule(qq, kk, torch.zeros_like(vv), gg, bb, _fit(_state(plan, layer, src, seen), S))
            out = own_out + inh_out
            S = own_S + ed.gain * inh_S
            if ed.donor_end is not None:
                S = _fit(plan.donor[layer, ed.donor_end], S)
        seen[f"end{i}"] = S
        outs.append(out)
    if plan.capture_states is not None:
        plan.capture_states.update({(layer, n): x for n, x in seen.items() if plan.keep is None or n in plan.keep})
    return torch.cat(outs, dim=1)


def _mix(layer, x, plan: Plan):
    """Projection and causal convolution. A segment that reads from another state also gets that state's last tokens."""
    pre = layer.in_proj_qkv(x).transpose(1, 2)
    conv = lambda t: M.causal_conv1d_fn(t, layer.conv1d.weight.squeeze(1), layer.conv1d.bias, activation=layer.activation)
    out, w = conv(pre), layer.conv_kernel_size - 1
    padded = F.pad(pre, (w, 0))
    ctx = {f"start{i}": padded[..., s : s + w] for i, s in enumerate(plan.bounds[:-1])}
    ctx |= {f"end{i}": padded[..., e : e + w] for i, e in enumerate(plan.bounds[1:])}
    if plan.capture_states is not None:
        plan.capture_states.update({(layer.layer_idx, "conv", n): c.clone() for n, c in ctx.items() if plan.keep is None or n in plan.keep})
    if plan.layers is None or layer.layer_idx in plan.layers:
        source = {i: _reads_from(ed) for i, ed in plan.edits.items()}
        for i, ed in plan.edits.items():                      # a segment that continues from a donor's state also sees its last tokens
            if ed.donor_end is not None and source.get(i + 1) is None and i + 1 < len(plan.bounds) - 1:
                source[i + 1] = ed.donor_end
        for i, src in source.items():
            if src is None:
                continue
            key = (layer.layer_idx, "conv", src)
            c = _fit(plan.donor[key] if plan.donor is not None and key in plan.donor else ctx[src], pre)
            s, e = plan.bounds[i], min(plan.bounds[i] + w, plan.bounds[i + 1])
            out = out.clone()
            out[..., s:e] = conv(torch.cat([c.to(pre), pre[..., s:e]], -1))[..., w:]
    return out.transpose(1, 2)


def _forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    if _PLAN is None:
        return self._original_forward(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    assert cache is None, "plans run on full sequences without a cache"
    x = M.apply_mask_to_padding_states(hidden_states, attention_mask)
    B, L, _ = x.shape
    z = self.in_proj_z(x).reshape(B, L, -1, self.head_v_dim)
    b = self.in_proj_b(x).sigmoid()
    g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)
    q, k, v = torch.split(_mix(self, x, _PLAN), [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q, k = (t.reshape(B, L, -1, self.head_k_dim) for t in (q, k))
    v = v.reshape(B, L, -1, self.head_v_dim)
    out = run_segments(q, k, v, g, b, _PLAN, self.layer_idx)
    out = self.norm(out.to(x.dtype).reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
    return self.out_proj(out.reshape(B, L, -1))


def install(model) -> list[int]:
    """Patch every recurrent layer in place. Returns their indices ([] for a pure-attention model)."""
    idx = []
    for m in model.modules():
        if isinstance(m, M.Qwen3_5GatedDeltaNet) and not hasattr(m, "_original_forward"):
            m._original_forward = m.forward
            m.forward = _forward.__get__(m)
            idx.append(m.layer_idx)
    return sorted(idx)
