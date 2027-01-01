# Lean 4 proofs

Lean `v4.38.0-rc2` with Mathlib at the same tag. Build with `lake exe cache get && lake build`. No `sorry`, and only the standard axioms (printed at the end of `OrderProofs.lean`).

| In the paper | In Lean |
|---|---|
| Proposition 1, four routes | `Hybrid.order_symmetry` in `Routes/Layout.lean` |
| Proposition 2, no terms in an even number of routes | `OrderProofs.sum_rule` |
| Exchange and removal (Appendix C) | `OrderProofs.midpoint_sub_removed` |
| Theorem 3, what order leaves behind | `OrderProofs.order_difference`, `order_difference_zero` |
| Theorem 4, every state has a past in every order | `OrderProofs.reach_eq`, `reach_perm` |
| Proposition 5 (ii), default and choice | `OrderProofs.H_last_eq`, `H_first_eq`, `last_right_iff`, `first_right_iff` |

Proved on paper only: the share formula in Proposition 2, part (i) of Proposition 5, the cap for one state (Proposition 6) and the leakage identity (Theorem 7).
