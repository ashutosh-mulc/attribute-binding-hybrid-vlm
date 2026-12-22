# E017: Does the separation come from pre-training or from instruction tuning? (Qwen3.5 Base models; gate G17)

_Pre-registered 2026-12-22, before any Base-model run. Do not edit the sections above "Results" after a run exists._

## Question
E012 found in the instruction-tuned Qwen3.5-0.8B and 4B that a later image needs an inherited state that has read an
image, carried by the early DeltaNet layers. Do the pre-trained checkpoints (`Qwen/Qwen3.5-0.8B-Base`, `-4B-Base`, same
architecture, same chat template in their tokenizer config) behave the same? If yes, the mechanism is learned in
pre-training; if not, post-training creates it.

## Setup
`code/qwen/g12.py` unchanged (the E012 grid: reset, unrelated-image state, blank-image state, early/rest layer rewinds,
question mask, predicative captions). Kaggle T4; 0.8B-Base float32, 4B-Base float16.

## Gate G17 (dev seeds 2100-2149, 50 scenes, 0.8B-Base)
| Check | Pass |
|---|---|
| valid | identities within DECISIONS.md D17, every score finite |
| c1 the Base model answers about the first image | recall usual strict >= 0.60 |
G17 passes iff valid and c1. It checks only that yes/no scoring works for a pre-trained model. Logged: everything else.
On fail: (human) — the Base model does not follow the yes/no format; the comparison would need another scoring method.

## Test tier (after G17): test seeds 3600-3899, both Base sizes
The same 300 scenes as E012, so each Base model is compared scene by scene with its instruction-tuned version.
Rules S0-S6 of E012, unchanged (scripts/e012_rules.py). Logged, not decided: for every condition, the paired difference
in strict accuracy, Base minus instruction-tuned, with 95% bootstrap intervals.
Reading: S0, S1 and S4 pass for a Base model -> the mechanism is present after pre-training.

## Cost
Gate about 15 min; test about 1 h (0.8B-Base) and 1.5 h (4B-Base).

## Disclosure
Hypotheses and thresholds come from the instruction-tuned results (E009, E012). Nothing was run on a Base model before
this was written. The test scenes are the E012 scenes, reused on purpose for the paired comparison; no choice for the
Base models was tuned on them.

## Results
### Launch note (2026-12-22)
The first gate launch (revision 57abef7) stopped after 57 s, before any score: the Base repos have no
`chat_template.jinja`, so the processor had no chat template. Their tokenizer config carries one, identical character for
character to the instruction-tuned model's template of the same size (checked for 0.8B and 4B). `harness.py` now falls
back to the tokenizer's template when the processor has none; instruction-tuned models are unaffected (they have the
file). Relaunched unchanged otherwise.

### Gate G17 (dev 2100-2149, 50 scenes, 0.8B-Base float32, Kaggle T4, run ab-e017-base-gate v2, revision 2c2d7f6)
`results/qwen/E017/gate/out/g12_summary.json`, computed by `scripts/e017_gate.py` into `results/qwen/E017/gate.json`.
Valid: identities <= 5.7e-6, every score finite; 545 s.

| Check | Value | Pass |
|---|---|---|
| c1 recall usual strict | 0.88 | yes |

**Decision: G17 passed.** Logged (dev, not evidence), E012 rules computed on these scenes: reset 0.88 -> 0.10;
unrelated-image state 0.86; first-third rewind 0.18, the rest 0.88; predicative frame reset 0.84 -> 0.06. The pattern of
the instruction-tuned model is already there in the pre-trained checkpoint.

### Test tier, 0.8B-Base float32 (scenes 3600-3899, Kaggle T4, run ab-e017-base-08b, revision 6812f45)
`results/qwen/E017/main_08b/out/g12_summary.json`; rules in `results/qwen/E017/rules_08b.json`, paired comparison by
`scripts/e017_paired.py` in `results/qwen/E017/paired_08b.json`. Valid: identities <= 1.4e-5, every score finite.

| Rule | Value [95% CI] | Pass |
|---|---|---|
| S0 reset costs | 0.84 -> 0.09, 0.75 [0.70, 0.80] | yes |
| S1 another image's state keeps | 0.82, cost 0.02 [-0.01, 0.04] | yes |
| S2 state plus question mask restores the last image | 0.75 (limit 0.80) | **no** |
| S3 the state adds to the mask | 0.05 [0.02, 0.09] over 0.70 (limit 0.10) | **no** |
| S4 the first third of the layers carries it | 0.15, cost 0.69 [0.64, 0.74] | yes |
| S5 the other layers are not needed | 0.85, cost -0.01 [-0.04, 0.01] | yes |
| S6 paraphrase | reset 0.86 -> 0.09, swap 0.84 | yes |

Same pass/fail pattern as the instruction-tuned 0.8B (E012). Reading fixed in advance: S0, S1 and S4 pass, so the
mechanism is present after pre-training. Paired by scene, Base minus instruction-tuned is within 0.07 in strict accuracy
in every first-image condition; its contrasts H are less than half as large (1.56 vs 3.64 usual).

### Test tier, 4B-Base float16 (scenes 3600-3899, Kaggle T4, run ab-e017-base-4b, revision 6812f45)
`results/qwen/E017/main_4b/out/g12_summary.json`; rules in `results/qwen/E017/rules_4b.json`, paired comparison in
`results/qwen/E017/paired_4b.json`. Valid: identities <= 0.016 (float16, D17), every score finite.

| Rule | Value [95% CI] | Pass |
|---|---|---|
| S0 reset costs | 1.00 -> 0.12, 0.88 [0.84, 0.91] | yes |
| S1 another image's state keeps | 1.00, cost 0.00 [0.00, 0.00] | yes |
| S2 state plus question mask restores the last image | 0.93 (limit 0.80) | yes |
| S3 the state adds to the mask | does not apply (mask alone 0.89) | - |
| S4 the first third of the layers carries it | 0.39, cost 0.61 [0.55, 0.66] | yes |
| S5 the other layers are not needed | 1.00, cost 0.00 [0.00, 0.00] | yes |
| S6 paraphrase | reset 1.00 -> 0.16, swap 1.00 | yes |

Same pass/fail pattern as the instruction-tuned 4B (E012). Paired by scene, Base minus instruction-tuned on the
first-image question is 0.00 in strict accuracy under the usual condition and +0.09 [0.06, 0.13] under the reset.
