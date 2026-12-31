import torch
from order_in_state.gdn import Edit, Plan, rule, run_segments
from order_in_state.theory import leakage_identity, order_decomposition


def ops(L, seed, basis=None, B=2, H=3, D=16):
    r = torch.Generator().manual_seed(seed)
    k = torch.randn(B, L, H, D, generator=r)
    if basis is not None:
        k = k * 0 + torch.randn(B, L, H, len(basis), generator=r) @ torch.eye(D)[basis]
    q, v = torch.randn(B, L, H, D, generator=r), torch.randn(B, L, H, D, generator=r)
    return q, k, v, -0.03 * torch.rand(B, L, H, generator=r), torch.rand(B, L, H, generator=r)


def cat(*xs):
    return tuple(torch.cat(t, 1) for t in zip(*xs))


def test_all_routes_on_equals_plain():
    x = cat(ops(5, 0), ops(70, 1), ops(66, 2), ops(9, 3))
    b = [0, 5, 75, 141, 150]
    plain, _ = rule(*x)
    edited = run_segments(*x, Plan(b, {1: Edit(), 2: Edit()}), 0)
    assert (plain - edited).abs().max() < 1e-4


def test_decomposition_is_exact():
    d = order_decomposition(rule(*ops(5, 9))[1], ops(40, 1), ops(40, 2))
    assert d["residual"].max() < 1e-5


def test_no_overlap_and_no_fade_hides_order():
    A, B = ops(20, 1, list(range(8))), ops(20, 2, list(range(8, 16)))
    A, B = ((*x[:3], x[3] * 0, x[4]) for x in (A, B))
    assert order_decomposition(None, A, B)["total"].max() < 1e-6


def test_overwrite_equals_leakage():
    lhs, rhs = leakage_identity(rule(*ops(30, 1))[1], ops(30, 2))
    assert ((lhs - rhs).abs() / lhs).max() < 1e-9


def test_routes_off_makes_carried_state_symmetric():
    """With erase and fade off and an empty prefix, A-then-B and B-then-A leave the same state."""
    A, B = ops(20, 1), ops(20, 2)
    ends = []
    for x, y in ((A, B), (B, A)):
        cap = {}
        nothing = tuple(t[:, :0] for t in x)
        run_segments(*cat(nothing, x, y), Plan([0, 0, 20, 40], {2: Edit(erase=False, fade=False)}, capture_states=cap), 0)
        ends.append(cap[0, "end2"])
    assert (ends[0] - ends[1]).abs().max() < 1e-4


def test_shared_key_heads():
    """Qwen3.5-4B and 9B have more value heads than key heads."""
    def wide(seed):
        q, k, v, g, b = ops(30, seed)
        r = torch.Generator().manual_seed(seed)
        return q, k, torch.randn(2, 30, 6, 16, generator=r), -0.03 * torch.rand(2, 30, 6, generator=r), torch.rand(2, 30, 6, generator=r)
    A, B = wide(1), wide(2)
    lhs, rhs = leakage_identity(rule(*A)[1], B)
    assert ((lhs - rhs).abs() / lhs).max() < 1e-9
    assert order_decomposition(None, A, B)["residual"].max() < 1e-5


def test_unmarked_reads_like_the_first_input():
    """With reads off, input 2 is read exactly as if input 1 had never come."""
    P, A, B = ops(5, 0), ops(20, 1), ops(20, 2)
    edited = run_segments(*cat(P, A, B), Plan([0, 5, 25, 45], {2: Edit(read=False)}), 0)[:, 25:]
    alone, _ = rule(*cat(P, B))
    assert (edited - alone[:, 5:]).abs().max() < 1e-4


def test_inputs_encoded_apart_join_exactly():
    """Reading each input from the prefix state and then folding it in equals composing the maps S -> a T S + Q."""
    P, A, B = ops(5, 0), ops(20, 1), ops(20, 2)
    cap = {}
    out = run_segments(*cat(P, A, B), Plan([0, 5, 25, 45], {2: Edit(read=False)}, capture_states=cap), 0)
    S0 = rule(*P)[1]
    alone, _ = rule(*B, S0)
    assert (out[:, 25:] - alone).abs().max() < 1e-4                     # B is encoded as if A were not there
    QB = rule(*B)[1]
    TB = rule(B[0], B[1], B[2] * 0, B[3], B[4], rule(*A, S0)[1])[1]
    assert (cap[0, "end2"] - (TB + QB)).abs().max() < 1e-4              # and still joins A's memory exactly


def test_borrowed_state_serves_the_whole_batch():
    P, A, B = ops(5, 0), ops(20, 1), ops(20, 2)
    d = rule(*ops(9, 5, B=1))[1]
    out = run_segments(*cat(P, A, B), Plan([0, 5, 25, 45], {2: Edit(donor_read="end1")}, donor={(0, "end1"): d}), 0)[:, 25:]
    want, _ = rule(*B, d.expand(2, -1, -1, -1))
    assert (out - want).abs().max() < 1e-4


def test_real_questions_are_balanced():
    from collections import Counter
    from order_in_state.real import ROOT, Pool
    if len(list((ROOT / "docci" / "images").glob("*.jpg"))) < 900:
        import pytest
        pytest.skip("DOCCI photographs not here yet")
    p = Pool("docci")
    pairs = p.pairs(20)
    by = {i.id: i for i in pairs}
    for i in pairs:
        if i.meta["family"] != "content":
            assert by[i.twin].answers == i.answers[::-1] and by[i.twin].question == i.question     # reversing the inputs reverses the answer
    for items in (pairs, p.ranks(6), p.lists(6)):
        n = Counter(i.answers[0] for i in items)
        assert n["Yes"] == n["No"]
    used = [x for i in pairs if i.meta["word"] == "first" and i.meta["flip"] == 0 and i.meta["about"] == 0 for x in i.meta["inputs"]]
    assert len(used) == len(set(used)) and not set(used) & {f["id"] for f in p.fixed}
