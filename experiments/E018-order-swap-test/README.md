# E018: Does the inherited DeltaNet state decide which image is "first"? (test scenes, both sizes)

_Pre-registered 2026-12-22, before any run on test scenes. Do not edit the sections above "Results" after a run exists.
Kaggle T4 only; no smoke test (no local runs any more)._

## Question
E015 (50 dev scenes, Qwen3.5-0.8B) reversed which of two look-alike images inherits an "after an image" DeltaNet state,
keeping token order, positions and the attention cache unchanged. The answer moved to the other image in all 50 scenes:
0.8B answers from the image whose state has read no image before it (the **unmarked** image), whether the question says
"first" or "last", with or without "Picture N:" labels. But 0.8B cannot select by the order word at all (pair 0.00 in
E015, usual condition). The question that matters for the paper needs a model that follows "first" and "last" (4B: pair
0.90 in E007): **when the marks are reversed, do "first" and "last" follow the states or the positions?** And does the
0.8B result hold on test scenes?

## Setup (code/qwen/g15.py, unchanged except `--split`, `--readme` and a dtype-aware `identity_ok`)
- Exactly E015's variants, arms, formats and wordings (see its README and the g15.py docstring): P first, Q second.
  **usual** S0 / after P; **rw** S0 / S0; **markP** SO / after P-from-SO; **swap** SO / S0 (P marked, Q unmarked).
  SO = the state after the chat prefix and the first image of the next scene, as E012's sw_other.
- **recall** asks about the first image (Q = P's colour-swapped twin); **pair** asks about the last image (P = Q's
  twin; also with the question hidden from P's block, `_R6`). Formats U (E007 prompt) and L ("Picture N:" labels;
  W1 "first/last image", W2 "Picture 1/2").
- Test seeds 3600-3899 (n = 300), the scenes of E012, so that swap and markP sit beside E012's sw_other.
  Qwen3.5-0.8B float32 and Qwen3.5-4B float16, Kaggle T4. Identities on the first 10 scenes (`--route-n 10`).
- Validity (D17): same-route identity (I10_noop) <= 1e-4 float32 / 1e-3 float16; different-route identities
  (I10_split, I10_plain, I15_c0split) <= 1e-3 / 0.10; every score finite.

## Rules (fixed now; computed by `scripts/e018_rules.py`; each model decided separately)
Per-scene H from each quadruple (rows = the asked-about image). An answer follows the **asked-about** image if the 95%
bootstrap CI of mean H is above 0 and pairing (share of H > 0) >= 0.70; the **other** image if the CI is below 0 and
pairing <= 0.30; **neither** otherwise (E015's thresholds). recall asks about P, pair about Q.

| Rule | What it checks | Pass / outcome |
|---|---|---|
| V | valid | identities within D17 limits, every score finite |
| O0 | the effect this test builds on reproduces | recall U W1: strict(usual) >= 0.70 and strict(rw) <= 0.20 |
| **O1 (primary)** | recall U W1 **swap**: which image "first image" picks | P / Q / neither |
| O2 | pair U W1 **swap**: which image "last image" picks | P / Q / neither |
| O3 | the pair arm can speak to the meaning of "last" | pair U W1 strict(usual) >= 0.70 |

**Reading** (from O1, O2; read only if V and O0 pass):

| O1 ("first") | O2 ("last") | Reading | What the paper can say |
|---|---|---|---|
| Q | P | **reference** | the order words follow the states: the image whose state has read no image is "first". The inherited state carries which image is which, and position does not override it. Needs O3. |
| Q | Q | **default** | the unmarked image is answered whatever the order word; with O3 (the model follows "last" normally) the state overrides the wording. Without O3 (0.8B) this is E015's reading. |
| P | Q | **position** | order words follow position when the states differ; the state makes the images distinct but does not order them. At 4B the paper says so and keeps the E015 result as a small-model default. |
| P | P | marked-default | the marked image is answered whatever the word; report. |
| any neither | | mixed | report as such; no ordering claim at that size. |

Expected (from E015 dev): 0.8B **default** without O3. No prediction for 4B; each reading above is a result.
Logged, not ruled: the same two verdicts for format L (W1, W2) swap, which shows whether "Picture N:" labels give 4B an
index that does not depend on the state; markP, rw and usual in every format; pair `_R6` variants; all descriptive
measures (strict, answer accuracy, yes-rate, AUC); and a cross-check of usual and rw (recall U W1) against E012's
scores on the same scenes (computed by g12.py; differences up to the different-route limit are expected).
On fail of V: (human). On fail of O0 at a size: the swap cannot be read there; report, no rerun.

## Cost
Per scene about 15-25 s at 0.8B and 25-40 s at 4B on a T4 (E015 took 24 s per scene on the Mac's GPU; E011 on the Mac
and E012 on a T4 took 14.9 and 9.0 s with similar machinery). About 1.3-2.1 h + 2.1-3.3 h, 3.4-5.4 GPU h. Quota on
2026-12-22: 14.0 of 30 h used (refresh 26 Dec 00:00 UTC); E016 and E017 plan about 6.5 h more.

## Disclosure (written before any E018 run)
- Known before: all of E007-E017 that has run, including E012's usual, rw and sw_other on these 300 test scenes at both
  sizes (recall strict usual 0.87 / 1.00, rw 0.04 / 0.03, sw_other 0.85 / 0.99 at 0.8B / 4B) and E015's dev result
  above. No swap or markP condition has run on any test scene.
- g15.py changes since E015's run (git diff): `--split` (default dev), `--readme` (default E015's), `--device` default
  cuda, and `identity_ok` left null for float16 (validity is judged by the rules script from the raw values, per D17).
  The scoring path is unchanged. This README is not shipped to Kaggle, so the summary's README hash is empty; the
  bundle's REVISION (the commit that pre-registers this file) identifies it.
- `scripts/e018_rules.py` was tested on E015's saved dev scores (no model run): reading **default**, V and O0 pass;
  constructed inputs give **reference** (pair-swap rows flipped), **position** and **mixed** as built; float16 limits
  accept a 0.05 split identity and reject a 0.005 no-op identity.

## Results
