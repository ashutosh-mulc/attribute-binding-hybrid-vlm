# E009: Does the inherited DeltaNet state keep two images apart? (confirmation on fresh test scenes)

_Pre-registered 2026-12-21, before any E009 run. Not yet launched. Do not edit the sections above "Results" after a
run exists._

## Question
In E007 (test seeds 3000-3299), rewinding the DeltaNet state at the second image removed the model's ability to
answer about one of two look-alike images, at both sizes, while hiding the other image from the question as well
restored the later image's answer. No E007 rule covered this. Does it hold on scenes no experiment has used?

## Setup
As E007 (code/qwen/g7.py, unchanged), arms `pair` and `recall` only, test seeds 3300-3599 (n = 300),
Qwen3.5-0.8B float32 and Qwen3.5-4B float16. Question wordings, rewind and masks as in E007.
Rules are computed after the fetch by `scripts/e009_rules.py <g7_summary.json>` (CPU, from the saved scores).

## Rules (fixed now)
`strict` = share of scenes with all four comparisons correct; `pairing` = share with H > 0. Intervals are 95% paired
bootstrap over scenes (5,000 resamples, seed 2027). A model size's rules count only if `main/valid` passes.

| ID | Claim | Rule | E007 value 0.8B / 4B |
|---|---|---|---|
| N1 | The rewind removes the answer about the first of two look-alike images | strict(T4_twin) >= 0.70, and strict(T4_twin) - strict(T4_twin_rw) >= 0.50 with CI lower >= 0.40 | 0.89, drop 0.85 / 1.00, drop 0.96 |
| N2 | The later image's binding survives the rewind | strict(T3_twin_R1R6) >= 0.80, and strict(T3_twin_R1R6) - strict(T3_twin_R1) >= 0.40 with CI lower >= 0.30 | 0.93, gain 0.88 / 1.00, gain 0.69 |
| N3 | The damage is specific to look-alike images | [drop in N1] - [strict(T4_other) - strict(T4_other_rw)] >= 0.40 with CI lower >= 0.30 | 0.77 / 0.94 |
| N4 | The rewind also removes the last-image answer (only where strict(T3_twin) >= 0.70) | strict(T3_twin) - strict(T3_twin_R1) >= 0.30 with CI lower >= 0.20 | not applicable (0.01) / 0.59 |
| N5 | 0.8B answers from whichever image came first (0.8B only) | pairing(T3_twin) with CI upper <= 0.20, and pairing(T4_twin) with CI lower >= 0.80 | 0.02, 0.99 / - |

A claim is made for "both sizes" only if its rule passes at both. A failed rule is reported, and the paper's text is
revised to match.

## Cost
E007 took 5,447 s (0.8B) and 7,856 s (4B) with all three arms; without the blank arm, budget at most 3 GPU h in total.

## Disclosure (written before any E009 run)
- The hypothesis and every threshold were formed after seeing E007's results on test seeds 3000-3299. E009 is a
  confirmation on seeds 3300-3599, which no experiment has used.
- The rules script was checked by running it on the two E007 summaries, which reproduces the values in the table.
- The account offered in the paper (the inherited state marks an image as coming after something) is not tested here;
  E009 tests the behaviour only.

## Results

### 0.8B, float32 (test 3300-3599, n = 300; run ab-e009-sep-08b, revision be51f74)

Valid: identity checks I6, I7 and the same-route maximum all exactly 0, feature path 0, every score finite.
Wall time 3,037 s (10.0 s per scene). Rules from `scripts/e009_rules.py` on `results/qwen/E009/main_08b/out/g7_summary.json`:

| Rule | Value [95% CI] | Pass |
|---|---|---|
| N1 first image readable with twin after (strict) | 0.897 | yes |
| N1 drop under rewind | 0.867 [0.827, 0.903] | yes |
| N2 last image restored by rewind + question mask (strict) | 0.930 | yes |
| N2 gain over rewind alone | 0.880 [0.840, 0.917] | yes |
| N3 extra drop vs an unrelated first image | 0.817 [0.763, 0.870] | yes |
| N4 | not applicable: strict(T3_twin) = 0.00 < 0.70 | n/a |
| N5 pairing, last image after twin | 0.040 [0.020, 0.063] (upper <= 0.20) | yes |
| N5 pairing, first image with twin after | 0.977 [0.957, 0.990] (lower >= 0.80) | yes |

Supporting means (exploratory): first image with twin after H 3.66, strict 0.90; same with rewind H -0.19,
strict 0.03; first image with an unrelated image after H 5.36 -> 5.11 under rewind (strict 0.91 -> 0.86).
Last image after twin H -2.42; rewind alone H 0.14 (strict 0.05); rewind + question mask H 5.53 (strict 0.93).
E007 M5-M7 also pass on these scenes; M8 fails again.

**Decision (0.8B):** confirmed. On fresh scenes, the inherited DeltaNet state is what lets the 0.8B model keep a
first image's binding readable when its colour-swapped twin follows; rewinding it removes that ability far more than
for an unrelated second image.

### 4B, float16 (test 3300-3599, n = 300; run ab-e009-sep-4b, revision be51f74)

Valid: identity checks I6, I7 and the same-route maximum exactly 0, feature path 0, every score finite.
Wall time 4,493 s (14.7 s per scene). Rules from `scripts/e009_rules.py` on `results/qwen/E009/main_4b/out/g7_summary.json`:

| Rule | Value [95% CI] | Pass |
|---|---|---|
| N1 first image readable with twin after (strict) | 1.000 | yes |
| N1 drop under rewind | 0.967 [0.947, 0.987] | yes |
| N2 last image restored by rewind + question mask (strict) | 0.997 | yes |
| N2 gain over rewind alone | 0.660 [0.607, 0.713] | yes |
| N3 extra drop vs an unrelated first image | 0.953 [0.930, 0.977] | yes |
| N4 last image after twin (strict 0.887 >= 0.70); drop under rewind | 0.550 [0.490, 0.610] | yes |
| N5 | 0.8B only | n/a |

Supporting means (exploratory): first image with twin after H 13.02 -> -0.95 under rewind (strict 1.00 -> 0.03);
with an unrelated image after H 16.84 -> 5.61 (strict 1.00 -> 0.99). Last image after twin H 8.16 (strict 0.89);
rewind alone H 0.48 (strict 0.34); rewind + question mask H 7.28 (strict 1.00).

**Decision (4B):** confirmed. At both sizes, on fresh scenes, rewinding the inherited DeltaNet state removes the
model's ability to choose between two look-alike images, far more than for an unrelated pair.

