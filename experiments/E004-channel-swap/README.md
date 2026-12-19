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
Run: Kaggle script kernel `ab-e004-g3-channel-swap` v1, Tesla T4, commit 50c00e5, launched under a recorded human
override before G1 was decided. 568 s of measurement. Summary: results/qwen/E004/out/g3_summary.json.

| Check | Result | Pass |
|---|---|---|
| c1 identity | same-image channel mix vs unmixed continuation: max delta 0.0 (route error vs plain forward 6.3e-5, logged) | yes |
| c2 localization | attention swap changes the strict decision on 0.89 [0.82, 0.95] of scenes; DeltaNet swap on 0.05 [0.01, 0.10] | yes |

Unswapped (100 scenes): pairing 0.98, choice 0.92, strict 0.87, mean H 7.99.

| Swap from the twin | H ratio [95% CI] (-1 = full transfer) | Pairing changed | Strict changed |
|---|---|---|---|
| attention KV, all 6 layers | -0.993 [-0.998, -0.988] | 1.00 | 0.89 |
| DeltaNet states, all 18 layers | +0.993 [0.988, 0.998] | 0.00 | 0.05 |
| both (= the twin) | -1.000 (max delta to the twin's own scores 0.0) | 1.00 | 0.88 |
| attention layer 3 | +0.96 | 0.00 | 0.04 |
| attention layer 7 | **-0.75** [-0.78, -0.72] | 0.99 | 0.87 |
| attention layer 11 | +0.84 | 0.01 | 0.08 |
| attention layers 15, 19, 23 | +1.00 | 0.00 | <= 0.01 |
| any single DeltaNet block | +0.99 to +1.00 | 0.00 | <= 0.03 |

## Gate decision
2026-12-20: **G3 passed** on its own criteria (c1, c2). It ran ahead of G1 under a human override; G1 then failed, so
how G3 is used depends on the user's pivot decision. Reading: what the caption learns about which colour goes with
which shape comes entirely through the softmax-attention KV (mostly the second attention layer, layer 7); swapping
all 18 Gated DeltaNet states between the twins changes nothing.
