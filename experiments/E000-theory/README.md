# E000: Numerical checks of the theory

- **Created:** 2026-12-19 · **Status:** ✓ done · **Resolves:** gate G0a
- **Provenance:** [provenance.yaml](provenance.yaml)
- **Code:** [code/qwen/theory_check.py](../../code/qwen/theory_check.py) · **Result:** results/qwen/theory_check.json

## Pre-registration

**Question.** Do the paper's propositions hold as stated, on random instances of the toy read model?

**Hypothesis.** L0, P1, P1b, P2, T3, P4 hold; any failure means the statement is wrong and must change before
experiments are designed around it.

**Pass criteria.** L0 |h| < 1e-10 for merged tokens; P1 |h| < 1e-9 (additive) and identity error < 1e-9;
P1b gated |h| > 1e-4 and content-free |h| < 1e-8; P2 τ→0 limit error < 1e-3, bound never violated, τ→∞ slope −1
(±0.01); T3 fixed-τ slope −1 (±0.05), log-N slopes within 0.1 of min(0, s·gap − 1); P4 ratio = α^L (rel. err
< 1e-6) for orthogonal background keys, unchanged (< 1e-6) when background precedes the objects.

## Runs

| Run | Date | Notes |
|---|---|---|
| theory_check.py (first) | 2026-12-19 | P2 failed on a check-design bug: absolute threshold |h| < 1e-4 at τ = 1e6 for an asymptotic claim (measured 4e-4, i.e. ~6,000× below τ = 1). Replaced by the correct rate test (slope −1). Other checks passed. |
| theory_check.py (final) | 2026-12-19 | All pass. |

## Results

- L0: max |h| 1.0e-13. P1: additive |h| 2.2e-13; identity error 4.3e-13.
- P1b: gated median |h| 82.7 (min 6.0); content-free values 1.1e-13 → the gate is a real second-order route.
- P2: τ→0 matches hard joint max to 2.8e-14; bound held on 400/400; τ→∞ slope −1.0000 (max dev 0.0018).
- T3: fixed-τ slope −0.995; log-N slopes −0.476/−0.135/0.022/0.000 vs predicted −0.5/−0.2/0/0
  (s·gap = 0.5/0.8/1.25/2); one-cue distractors dilute more than equal background in 12/12 settings.
- P4: after-objects ratio = α^L to 4e-13 (orthogonal background keys); before-objects change 6e-14.
  With random (correlated) background keys the ratio ranges −0.85…6.6: delta-rule erasure distorts the read,
  so the pure-decay claim is stated for orthogonal keys only; G2b measures real gates.

## Gate decision

G0a passed: `scripts/gate_ledger.py set G0a passed --evidence results/qwen/theory_check.json`.

## Conclusion

Supported, with two refinements to the plan's statements: (1) P1 holds for the raw linear read; Gated DeltaNet's
query-dependent output gate gives a second-order binding route (P1b), so the linear channel is not binding-blind
as a whole; (2) P4's pure decay needs background keys orthogonal to object keys.
