# E005: Length-aware logit scaling as a training-free fix (gate G4)

_Pre-registered 2026-12-20, before any G4 run (and before G2's result). Do not edit the sections above "Results"
after a run exists._

## Question
If extra visual tokens dilute the softmax read (T3), does multiplying the caption's attention logits by a factor that
grows with log N (SSMax-style) recover the binding decisions, without hurting colour recognition?

## Hypothesis
With a blank 1792-px image before the target (3,136 extra visual tokens), scaling the queries of the caption and
answer tokens in the 6 gated softmax-attention layers by lambda(N) = 1 + s ln(N / N0) raises strict accuracy by at
least 5 points, and colour-replacement choice does not drop by more than 2 points. T3 predicts recovery only if
s times the logit gap is large enough; the effect may be absent if G2 finds no dilution.

## Setup
- Model, harness, scenes and arm D-before at 1792 px as E003 (template T2; prefill + caption continuation).
- N = number of keys at the end of the image prefix; N0 = the same with no blank image. lambda(N0) = 1, so the
  undiluted setting is unchanged by construction. The hook multiplies the output of each attention layer's q_norm
  (after the norm, before RoPE) for continuation tokens only.
- Tuning: s from the fixed grid {0, 0.05, 0.1, 0.2, 0.3, 0.5}, chosen on dev seeds 2100-2149 (50 scenes, disjoint from
  the evaluation scenes) by strict accuracy; ties go to the smaller s.
- Evaluation: dev seeds 2000-2099 (100), s* vs s = 0. Replacement: true caption vs the same caption with object 0's
  colour replaced by an absent colour, both under the same intervention (2 decisions per scene).
- Code: code/qwen/g4.py; config: config.gate.yaml.

## Gate tier (G4)
| Check | Pass |
|---|---|
| c1 recovery | strict gain (s* minus s = 0) >= +0.05 and paired-bootstrap 95% CI lower bound >= +0.02 |
| c2 no harm | change in colour-replacement choice, CI lower bound >= -0.02 |

Logged: strict, choice, pairing and mean H for every s on the tuning scenes; H gain on the evaluation scenes.

On fail: report as a negative result (the fix does not transfer); if G2 also fails, the fix is moot.
Unlocks: E005 main (test split).

Cost: about 0.3 GPU h.

## Results

## Gate decision
