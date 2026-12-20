# Experiment design: staged gates — "Present but Unreadable" (Qwen3.5)

_Last updated: 2026-12-19 · Ledger: [gates.yaml](gates.yaml) · Plan: DECISIONS.md D11_

## Claim chain and kill order

The result we want: in Qwen3.5, attribute binding is linearly decodable from visual tokens, yet the text side's
read loses it in a way the theory predicts — the softmax channel's binding margin falls as Θ(1/N) in competing
visual tokens (fixed by log-N logit scaling), and the gated-DeltaNet channel loses it through state decay over
tokens written after the objects.

| # | Assumption | P(fails) | Damage if false | Cost to test | Gate |
|---|---|---|---|---|---|
| A0 | Theory: P1, P1b, P2, T3, P4 and Lemma 0 hold as stated | low | fatal (paper core) | minutes, CPU | G0a ✓ |
| A1 | Measurement: Qwen3.5 runs on Kaggle T4 in fp32, hooks are exact, scoring is sane | medium | blocks all | ~0.5 GPU h | G0b |
| A2 | Premise: binding is present in visual tokens but not fully read, in some regime | medium | redirects (C-only or "why it succeeds") | ~1 GPU h | G1 |
| A3 | Mechanism: H falls with N when only the decoder-side token count changes (softmax dilution) | medium-high | fallback to C-only paper | ~2 GPU h | G2 |
| A4 | Mechanism: DeltaNet state retains less binding when tokens follow the objects (measured in the state, not via ∏α) | high | drop P4 claim only | shares G2 capture | G2b |
| A5 | Localization: swapping one channel's cache/state between twins moves the decision | medium | weaker C claim | ~1 GPU h | G3 |
| A6 | Fix: log-N logit scaling recovers strict accuracy without hurting recognition | medium | drop fix claim | ~1 GPU h | G4 |

Kill order: G0a → G0b → G1 → G3 → G2 (+G2b from the same capture) → G4. (R1: G3 runs before G2 so we know
which channel carries binding before attributing dilution to it.)

## Principles

1. The cheapest test that could kill the idea runs first. 2. Gates use fixed seeded dev subsets, never the full
data. 3. A failed gate is a result. 4. The launcher enforces gates; overrides are recorded; only the human waives.
5. Gate numbers never go in the paper. 6. Nothing is tuned on test.

## Splits (fixed once)

- Rendered twins (code/synth.py generator): **dev = seeds 2000–2149** (150 quadruples; smaller gates take the
  first 20 / 100), **test = seeds 3000–3899** (900). Main tables report test.
- ColorSwap (Voxel51 copy): permutation with seed 0; dev = first 150 pairs, test = the remaining 850.

## Two ways to vary N (revision R1, 2026-12-19, before any Qwen run)

N always means the **logged number of post-merge visual tokens**, never canvas size.
- **Arm D (decoder-controlled, primary for mechanism).** The vision encoder runs on each image separately, so
  blank extra images leave the target image's tokens bit-identical (checked in G0b c6) while the decoder sees more
  visual tokens. Extra blank images are placed **before** the target image (softmax count dilution only: the
  DeltaNet state's object content is written after them) or **after** it (count dilution + DeltaNet decay).
  Extra tokens per level: 0, ~196, ~784, ~3136 (one blank image of 448 / 896 / 1792 px).
- **Arm E (end-to-end, secondary).** Blank canvas grows 256 → 512 → 1024 → 1792 px (64 → 3136 tokens) with the
  256-px scene fixed in pixels at the centre. Confounded (encoder context, positions), so it is reported for realism
  and never gates the mechanism claim.
- Base scenes are 256 px, not 224: Qwen3.5's processor upsamples anything below 256x256 (shortest_edge 65536 px).
  One merged token = one 32x32 cell, so a base scene is 8x8 = 64 tokens; synth.py layouts are scaled by 256/224.
- Known asymmetry of arm D: under M-RoPE an image advances positions by its grid side, so a blank 1792-px image
  placed *after* the target moves the question only ~58 positions further from it (not 3136). Before-placement
  leaves all target-question relative positions unchanged. Logged; G3 separates the channels.

## Gates (thresholds are first proposals made without data; revised R1 before any Qwen run)

Run order: G0b → G1 → G3 → G2 + G2b (one capture) → G4. All intervals are 95% paired bootstrap over scene IDs
(5,000 resamples, seed 2027); every N level reuses the same scene IDs.

| Gate | Tests | Sample | Pass (computed into `gate/*`) | On fail | Unlocks |
|---|---|---|---|---|---|
| **G0a** ✓ | Theory numerics | random instances (CPU) | all six checks in code/qwen/theory_check.py | fix statement | G0b |
| **G0b** | Harness | dev 20, prenominal, 256 px, Qwen3.5-0.8B fp32 | c1 hooked vs plain yes–no logit max\|Δ\| < 1e-4; c2 colour-replacement choice ≥ 0.90 (40 decisions); c3 per layer readable: attention probs, DeltaNet α/β gates, output-gate values, recurrent state; c4 post-merge token counts as expected for 256/512/1024/1792-px canvases and 448/896/1792-px blanks and object-token indices match renderer coordinates on 20/20; c5 throughput; c6 target-image tokens bit-identical (max\|Δ\| < 1e-5) with and without an extra blank image | c1: transformers version / kernel fallback; c2: prompt format, then (human); c6 fails: arm D impossible → (human) | G1, all Qwen engineering |
| **G1** | Premise: present but not fully read | dev 150 (train probes on dev scenes with 11 shape pairs, test on 4 held-out pairs) | c1 standardised twin probe (colour of a named shape; one-hot BoW control = 0.50) on object visual tokens ≥ 0.90 at some layer; c2 replacement choice ≥ 0.90; c3 "not fully read", in ≥ 1 regime (256 px, 1024 px canvas, or 3-object one-cue distractor): strict ≤ 0.80, or mean H ≤ mean max(\|A\|,\|B\|), or readout-position probe ≤ visual-token probe − 0.10. Readout-position probe (last token of "What colour is the <shape>?", per layer) is always logged | c3 fails in all regimes → (human) pivot to "why it succeeds" (C-only) | G3, G2 |
| **G3** | Which channel reads | dev 100, 256 px | c1 identity: swapping caches between identical images changes score < 1e-4; c2 swapping one channel's cache/state between twins flips ≥ 20% of strict decisions (CI lower bound ≥ 10%) | (human) | E004 main |
| **G2** | Softmax dilution | dev 100; arm D-before (primary) + arm E | c1 arm D-before: R = mean H(max extra) / mean H(0) has CI upper bound < 0.70 (mean H ≤ 0 counts as R ≤ 0); c2 arm D-before mean H non-increasing across levels (no step with paired increase whose CI excludes 0); c3 arm E point estimate R < 1. Logged, not gating: log-log slope (only if all means > 0), attention mass from readout tokens onto object tokens per attention layer | (human): C-only paper, T3 as a limit | E003 main, G4 |
| **G2b** | DeltaNet retention vs gating | same capture: arm D-after vs D-before | c1 state-level binding retention: twin-probe accuracy (or crossed read with fixed queries) on each DeltaNet layer's recurrent state at the caption, after vs before, ratio of above-chance accuracy < 0.80 at the largest extension (CI excluding 1) in ≥ 1 layer group; c2 behaviour: mean H(after) < mean H(before), CI excluding 0. Logged, not gating: measured ∏α over the extra tokens; per-layer split of binding into raw read S·q vs output-gate route (P1b) | drop P4 claim; keep T3 | P4 main |
| **G4** | log-N fix | dev 100, arm D-before at the largest extension | c1 strict gain point estimate ≥ +5 points and CI lower bound ≥ +2; c2 replacement-choice change CI lower bound ≥ −2 points | report as negative | E005 main |

Cost per tier (to refine with G0b throughput): G0b ≈ 0.5 GPU h; G1 ≈ 1; G3 ≈ 1; G2+G2b ≈ 3; G4 ≈ 1; main tiers
(test split, 0.8B + 4B replication) ≈ 10–15 GPU h. Weekly Kaggle quota 30 h (reset Sat 00:00 UTC).

R2 (2026-12-20, before G1/G3 run): G0b waived by the user (D13). Lessons L1-L4 from its c6 failure (experiments/E001-harness/README.md) applied: exactness checks compare the same route on both sides and log their noise floor; tolerances are also reported in units of s and H. Exact G1/G3 definitions: experiments/E002-premise/README.md, experiments/E004-channel-swap/README.md. Thresholds unchanged.

R3 (2026-12-20, D14): G1's c1 is mis-specified (E002 erratum, lesson L6); the before-image effect from E003 is the
lead. **G5** (E006, dev 100 = E003's scenes): which route carries the before-image loss (DeltaNet state R1, attention
leakage R2, position R3; R5 = clean target must recover >= 0.70). **G6** (same run): the DeltaNet state rewind at the
image boundary recovers >= 0.50 without lowering replacement accuracy. Requires G3. Budget 0.5 GPU h. Thresholds and
the smoke-test disclosure are in experiments/E006-before-routes/README.md.

R4 (2026-12-20, D15): G5 and G6 passed. One family stays (Qwen3.5 only; no all-attention control). E007 is E006's
main tier: **G7** (twin-first flip and its two routes, dev 2100-2149), **G8** (rewind with an unrelated earlier image:
benefit and the collateral test, same run), **G9** (Qwen3.5-4B in float16: finite, identities, fp16 noise on 0.8B,
task sanity, feature path, dev 2000-2009); main tier test seeds 3000-3299 for 0.8B (float32) and 4B (float16), rules
M1-M8. Budget at most 8 GPU h. Details: experiments/E007-confirm/README.md.

Framing rule (R1): the paper must not depend on both mechanisms. If only softmax dilution holds, or only the
DeltaNet effect, the paper follows the evidence; claims name a mechanism only after its gate passes.
