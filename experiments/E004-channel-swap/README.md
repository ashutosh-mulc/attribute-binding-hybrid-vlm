# E004: Which channel reads the binding — attention KV vs Gated DeltaNet state (gate G3)

_Pre-registered 2026-12-20, before any G3 run. Do not edit the sections above "Results" after a run exists._

## Question
In Qwen3.5-0.8B, the caption tokens can learn about the image only through the cache: the key/value memory of the
6 gated softmax-attention layers and the recurrent + convolution states of the 18 Gated DeltaNet layers. Which of
the two carries the information about which shape has which colour?

## Hypothesis
At least one channel carries it: giving image A the twin's state in that channel alone turns A's decision into
B's (the interaction H changes sign), so the strict decision changes on a large share of scenes. The one-scene
preview in E001 (A 9.18, B -6.41, A with B's attention -6.43, A with B's DeltaNet state 9.51) suggests attention.

## Setup
- Model, scoring and scenes as E002 base regime: dev seeds 2000-2099 (100), 256 px, template T1.
- Per scene: prefill each twin's image prefix (all tokens up to and including `<|vision_end|>`; identical for both
  captions), then continue with each caption from a copy of the cache. Variants: unswapped (`base`); twin's
  attention KV in all 6 layers (`attention`); twin's DeltaNet recurrent + conv states in all 18 layers (`gdn`);
  both (`all`, must reproduce the twin's own scores); single attention layers; single DeltaNet blocks (the 3 layers
  before each attention layer).
- Lesson L1 (like with like): the identity check mixes a channel from a second prefill of the same image and
  compares with the unmixed continuation (same route). The route error against the plain forward (measured at
  6.3e-5 in E001) is logged separately on 20 scenes. Lesson L2: every effect is reported in H units as well.
- Code: code/qwen/g3.py; config: config.gate.yaml.

## Gate tier (G3)
| Check | Pass |
|---|---|
| c1 identity | max \|delta s\| < 1e-4 between a same-image channel mix and the unmixed continuation (4 x 100 scores, both channels) |
| c2 localization | for at least one channel (attention or gdn), the strict decision changes on >= 20% of scenes, paired-bootstrap 95% CI lower bound >= 10% |

Logged: H under each swap and its ratio to the unswapped mean H (-1 = full transfer, 0 = no effect), pairing
changes, swap-all vs twin max delta, single-layer and single-block swaps.

On fail: c1 -> cache handling bug: fix and rerun (measurement fix, recorded). c2 -> (human): neither channel alone
carries the binding (redundant or distributed); decide with the per-layer logs whether the channel claim is dropped.
Unlocks: E004 main (test split, 4B replication); G2's attribution of dilution to a channel.

Cost: about 0.3 GPU h (about 70 short continuations per scene).

## Results

## Gate decision
