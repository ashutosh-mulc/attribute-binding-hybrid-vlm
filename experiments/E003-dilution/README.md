# E003: Binding dilution with the decoder-side visual-token count (gates G2, G2b)

_Pre-registered 2026-12-20, before any G2 run. Do not edit the sections above "Results" after a run exists._

## Question
When only the number of visual tokens the decoder sees grows, and the target image's own tokens stay identical,
does the binding interaction H shrink (softmax dilution, T3)? And does the Gated DeltaNet state keep less binding
when 3,136 blank tokens are written after the objects than before them (P4, measured in the state)?

## Hypothesis
- G2: mean H falls as blank images are added before the target: H(1792 px) / H(none) clearly below 1 (T3 predicts
  roughly 1/N scaling of the selection part at fixed temperature), with no level-to-level increase.
- G2b: probe accuracy for the colour of a named shape, read from the DeltaNet recurrent state right before the
  caption, drops when the blank image comes after the target rather than before it; and H is lower after than before.

## Setup
- Model, harness and scenes as E002 (Qwen3.5-0.8B fp32, T4). Dev seeds 2000-2099 (100).
- Arm D (primary): no blank, or a blank 448 / 896 / 1792-px image (196 / 784 / 3,136 extra visual tokens, as logged
  by the harness) placed before or after the 256-px target. Every image is encoded on its own (E001 lesson L4), so
  the target's tokens are identical at every level. Template T2 ("Does the input show ...") at every level, including
  none. Scores from prefill (up to the last `<|vision_end|>`) + caption continuation.
- Arm E (secondary, confounded by the encoder): the 256-px scene centred in a 256 / 512 / 1024 / 1792-px canvas, T1.
- G2b state probe: for each DeltaNet layer, the recurrent state after the last image (B, 16 heads, 128 x 128) is read
  out with 2 fixed random unit queries per head (seed 2027), giving 4,096 numbers per layer. Colour-of-named-shape
  probe as E002 (per-shape logistic regression, StandardScaler, C = 1.0), evaluated by grouped 5-fold
  cross-validation over scenes (twins together; 0.50 = bag-of-words ceiling). Block = the 3 DeltaNet layers before
  each attention layer; block accuracy = mean of its layers. Retention = (acc_after - 0.5) / (acc_before - 0.5) at 1792 px.
- Code: code/qwen/g2.py; config: config.gate.yaml.

## Gate tier
| Gate | Check | Pass |
|---|---|---|
| G2 | c1 | arm D-before: R = mean H(1792) / mean H(none), paired-bootstrap 95% CI upper bound < 0.70 (mean H <= 0 counts as R <= 0) |
| G2 | c2 | arm D-before: no step between consecutive levels whose paired increase in mean H has a CI excluding 0 |
| G2 | c3 | arm E: point estimate of R(1792 / 256 canvas) < 1 |
| G2b | c1 | in >= 1 DeltaNet block, retention < 0.80 with bootstrap CI upper bound < 1 |
| G2b | c2 | mean H(after, 1792) < mean H(before, 1792), paired CI of the difference excluding 0 |

Logged, not gating: per-level strict/pairing/choice and mean H with CIs for all arms; attention mass from the answer
position onto the target's object cells, the whole target and the blanks, per attention layer and level; log-log
slope of mean H vs total visual tokens (only if every mean is positive); measured log prod(alpha) over the blank
image per DeltaNet layer (arm D-after); per-layer state-probe accuracies.

On fail: G2 -> (human): C-only paper with T3 as a limit (decide with the attention-mass logs). G2b -> drop the P4
claim; keep T3.
Unlocks: G2 -> E003 main and G4; G2b -> P4 main.

Cost: about 1 GPU h (E001: arm D 1792 forward 1.6 s; arm E 1792 canvas 4.3 s; about 30 s per scene).

## Results
Run: Kaggle script kernel `ab-e003-g2-dilution` v1, Tesla T4, commit 50c00e5, launched under a recorded human
override (after G3 passed, before G1 was decided; G1 later failed). Scene loop 3,734 s; wall 11,440 s (see L5).
Summary: results/qwen/E003/out/g2_summary.json (states in g2_states.npz, kept out of git). Extra visual tokens per
level: 0 / 196 / 784 / 3,136 (target: 64).

| Condition | Pairing | Choice | Strict | Mean H [95% CI] | Mean max(\|A\|,\|B\|) |
|---|---|---|---|---|---|
| no blank (T2) | 0.98 | 0.92 | 0.89 | 6.10 [5.35, 6.86] | 0.96 |
| blank 448 before | 0.97 | 0.90 | 0.83 | 5.66 [4.89, 6.42] | 1.29 |
| blank 896 before | 0.98 | 0.93 | 0.84 | 5.00 [4.34, 5.64] | 1.19 |
| blank 1792 before | 0.96 | 0.91 | 0.82 | 4.42 [3.77, 5.08] | 1.03 |
| blank 448 after | 0.99 | 0.92 | 0.88 | 6.48 [5.80, 7.15] | 1.32 |
| blank 896 after | 0.97 | 0.92 | 0.88 | 6.11 [5.46, 6.75] | 1.18 |
| blank 1792 after | 0.98 | 0.91 | 0.89 | 5.83 [5.21, 6.45] | 1.13 |
| canvas 256 (T1) | 0.98 | 0.92 | 0.87 | 7.99 [7.02, 8.95] | 1.21 |
| canvas 512 | 1.00 | 0.98 | 0.98 | 8.18 [7.39, 8.96] | 0.96 |
| canvas 1024 | 1.00 | 0.99 | 0.99 | 8.71 [8.02, 9.41] | 0.82 |
| canvas 1792 | 1.00 | 1.00 | 1.00 | 10.01 [9.55, 10.47] | 0.64 |

| Gate | Check | Result | Pass |
|---|---|---|---|
| G2 | c1 | R(before) = 0.725 [0.692, 0.756]; needs CI upper < 0.70 | **no** (narrowly) |
| G2 | c2 | steps -0.44 [-0.63, -0.26], -0.66 [-0.79, -0.54], -0.57 [-0.67, -0.48]: no increase | yes |
| G2 | c3 | R(arm E) = 1.25: H grows with the canvas | **no** |
| G2b | c1 | state probe at or below the bag-of-words ceiling in every DeltaNet layer even before the blank (0.33-0.54), so retention is undefined | **no** |
| G2b | c2 | H(after) - H(before) at 1792 = +1.41 [1.16, 1.66]: the opposite sign | **no** |

Logged: log-log slope of mean H vs total visual tokens (arm D-before) -0.08 (T3 at fixed temperature predicts -1).
Answer-position attention mass on the target falls 3-6x with a blank before it (layer 7: 0.019 -> 0.006; object cells
0.002 -> 0.001) while H falls only 27%. Measured log prod(alpha) over the 1792-px blank ranges from -4 to -2,805 per
DeltaNet layer, i.e. most layers wipe what was written before it, yet H after the blank stays at 0.96 of no blank.

## Gate decision
2026-12-20: **G2 failed** (c1 narrowly, c3) and **G2b failed** (c1, c2). Both are results; thresholds stay.
Reading (dev, gate tier):
- Binding weakens only mildly with more visual tokens, far from the Theta(1/N) of fixed-temperature dilution, and
  growing the canvas strengthens it.
- The decline depends on *where* the blank goes, not on how many keys the caption reads: with the same 3,136 extra
  keys, a blank after the target costs 4% of H, a blank before it 27%. A blank before the target changes the target's
  own tokens (they attend to it while being encoded in the decoder), so the loss is in what the target tokens hold,
  not in the caption's softmax read.
- The DeltaNet state holds no decodable binding even without the blank, matching G3: the read goes through softmax
  attention, and DeltaNet decay cannot remove binding the state never carried.

## Lesson L5 (2026-12-20)
The run held the GPU for 3.2 h, of which about 2.1 h were CPU-only state probes after the GPU work (1,620 logistic
fits on 4,096-dimensional, nearly separable data). A local timing on random data (0.02 s per fit) missed this: real
data needs far more solver iterations. From now on, GPU runs save arrays and stop; CPU analysis runs locally on the
saved arrays, timed on real data first.
