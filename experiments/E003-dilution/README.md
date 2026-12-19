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

## Gate decision
