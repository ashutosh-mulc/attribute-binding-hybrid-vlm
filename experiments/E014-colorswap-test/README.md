# E014: The DeltaNet-state results on the ColorSwap test split

_Pre-registered 2026-12-21, before any ColorSwap test item was loaded by a model. Do not edit the sections above
"Results" after a run exists._

## Setup
`code/qwen/g13.py --split test --n 300 --route-n 10` (all 300 official test items), unchanged from the G13 gate:
448-px images, the arms alone / recall / pair / harm of E013. Qwen3.5-0.8B float32 (Apple GPU of one Mac) and, if the
data can be made available to it, Qwen3.5-4B float16. Validity: identities <= 1e-4 (plain forward <= 1e-3) in float32,
<= 1e-3 (<= 0.10) in float16; every score finite. Rules computed by `scripts/e014_rules.py`.

## Rules (fixed now; strict = H > max(|A|, |B|); 95% paired bootstrap over items; each model decided separately)

| Rule | Claim | Pass |
|---|---|---|
| T0 | The model binds single images | alone pairing >= 0.85 and strict >= 0.65 |
| T1 | The rewind destroys the first-image answer | recall usual >= 0.60; usual - rw >= 0.50, CI lower >= 0.40 |
| T2 | Another image's state keeps it | recall usual - sw_other <= 0.20, CI upper <= 0.25 |
| T3 | A twin shown first captures the last-image answer | pair usual strict <= 0.40 |
| T4 | Hiding the question from the first image repairs it | pair usual_R6 strict >= 0.65 |
| T5 | An unrelated first image costs little | alone - harm usual <= 0.15, CI upper <= 0.20 |

Logged, not decided: rw_R6, sw_other_R6, pair rw and sw_other, harm rw, H, answers, yes-rate, AUC, and T1/T2 split by
caption source (human / other) and image generator.

At 4B, T3 and T4 are expected to be uninformative if 4B already answers the last image with the twin first (on the
synthetic scenes it did: strict 0.89); the rules are still computed and reported as they come out.

## Disclosure
Thresholds were set from the G13 development result (train split, 60 items, 0.8B: alone strict 0.83; recall 0.80 ->
rw 0.00, sw_other 0.78; pair usual 0.23, usual_R6 0.77; harm 0.77), with margins for sampling error. 4B has not been
run on ColorSwap. Images are diffusion-generated, not photographs.

## Results
### 0.8B, float32 (all 300 test items, Apple GPU, 2,898 s)
`results/qwen/E014/main_08b/g13_summary.json`, rules `results/qwen/E014/rules_08b.json`. Valid: identities <= 7.4e-5,
every score finite. Strict accuracy, difference [95% CI].

| Rule | Value | Pass |
|---|---|---|
| T0 single image: pairing / strict | 0.99 / 0.83 | yes |
| T1 rewind, first-image answer | 0.80 -> 0.00, 0.80 [0.76, 0.85] | yes |
| T2 another item's image state | 0.80 -> 0.78, 0.02 [-0.01, 0.05] | yes |
| T3 twin first, last-image answer | 0.20 | yes |
| T4 question hidden from the first image | 0.77 | yes |
| T5 cost of an unrelated first image | 0.83 -> 0.79, 0.04 [0.01, 0.08] | yes |

Logged: rw_R6 0.83, sw_other 0.32, sw_other_R6 0.80, pair rw 0.17; harm rw 0.83.

Breakdown (recall strict accuracy):
```
caption_source claude 2 n 39 usual 0.85 rw 0.00 sw_other 0.82
caption_source gpt-4 n 59 usual 0.76 rw 0.00 sw_other 0.73
caption_source human n 202 usual 0.81 rw 0.00 sw_other 0.79
image_source dalle3 n 148 usual 0.77 rw 0.00 sw_other 0.73
image_source midjourney n 3 usual 0.67 rw 0.00 sw_other 0.67
image_source sdxl n 149 usual 0.84 rw 0.00 sw_other 0.83
```

**Decision (0.8B): all rules pass.** 4B not run (pending the human's decision on uploading the data to Kaggle).

### 4B launch note (2026-12-22, before the 4B run)
The human approved running 4B on Kaggle from a private copy of the 300 test items (`scriech/ab-colorswap-test-448`,
images pre-resized to 448 px; the local loader gives pixel-identical images from it: max difference 0). `g13.py`'s
loader now searches the data folder recursively, so it finds the Kaggle mount; nothing else changed. The copy is to be
deleted after the run.

