# E011: Is the inherited DeltaNet state a "something came before" marker, or does it carry the first image? (gate G11)

_Pre-registered 2026-12-21, before any scored E011 run. A smoke test preceded it (see Disclosure). Do not edit the
sections above "Results" after a run exists. Dev scenes, Qwen3.5-0.8B float32, one Mac (Apple GPU), no Kaggle quota._

## Question
E007 and E009 (test scenes, both sizes) found two things that run through one mechanism, the DeltaNet state an image
inherits from the one before it:
- **Leak.** With the colour-swapped twin shown first, the answer about the last image follows the first image (0.8B
  strict 0.01); rewinding the state at the second image, together with hiding the question from the first, repairs it.
- **Separation.** With the twin second, the answer about the first image is right (strict 0.90); rewinding the state at
  the second image destroys it (0.04).

The paper says the two cannot be pulled apart by resetting. A reset replaces the inherited state with the state after
the chat prefix, which has seen no image. Two accounts of what the second image needs from the state:
- **H-marker.** The state only needs to say that an image came before. Any state that has read some image keeps the
  images apart, and a state that has read an image *other than the first* should stop the leak.
- **H-content.** The state needs the first image's own content. Replacing it with the state of a different image
  destroys separation just as the reset does.

(`paper_v4_math/` gives a linear account in which both effects are first-order in the same offset and decoupling is
possible iff two gradients on the state are not collinear. This experiment is an empirical probe of that question; it
does not measure the angle.)

## Setup (code/qwen/g11.py; its docstring is the exact definition)
- Machinery as E007 and E010 (g5.py `Runner`, g10.py `Probe` and `encode`, imported; neither is changed): each image
  encoded on its own, a prefix, the second image's block, then every question from copies of the cache. Prompt format U
  of E010 (images back to back, no labels), the E007 wording (`the first image` / `the last image`).
- First image P, second image Q. At the start of Q's block the DeltaNet recurrent and convolution states of all 18 layers
  (or a subset) are replaced; the attention cache is never touched.

| Variant | State at Q's block start |
|---|---|
| usual | the state after chat prefix + P |
| rw | the state after the chat prefix only (the E007 rewind) |
| sw_blank | the state after chat prefix + a **blank** 256-px image |
| sw_other | the state after chat prefix + an **unrelated scene** (next dev scene's first image) |
| rw_e, rw_m, rw_l | as rw, but only in the early (layers 0-7), middle (8-15) or late (16-23) DeltaNet layers; the other layers keep P's state |
| rw_R6 | rw, and the question and answer tokens cannot attend to P's block (the E007 R1+R6; reference only) |

- Arms: **recall** (question about the FIRST image P; Q = P's colour-swapped twin) and **pair** (question about the LAST
  image Q, the target; P = Q's twin). Quadruple rows = the asked-about image of a scene in {A, B}, columns = captions
  A, B; strict = H > max(|A|, |B|), as everywhere.
- Caption frames: **prenominal** (`a red square and a blue circle`, as every earlier run) and two paraphrases,
  **predicative** (`the square is red and the circle is blue`) and **participle** (`a square colored red and a circle
  colored blue`), from `code/synth.py`. The paraphrases run the four variants usual, rw, sw_blank, sw_other only; the
  layer thirds and rw_R6 run in the prenominal frame only. The wrong-colour control is scored in the prenominal frame
  only.
- Sample: dev seeds 2100-2129 (30 scenes, `--start 100 --n 30`), the scenes of E010 (so the usual and rw reference can be
  compared in the same session). One run, `--device mps`.
- Validity (first scene): (i) split chunk vs one chunk, (ii) a no-op state mix from a second prefill, both <= 1e-4;
  (iii) chunked vs the plain HF forward <= 1e-3; (iv) mixing in the state computed for P *alone* (the state-after-an-image
  path used for sw_blank and sw_other) must reproduce `usual` <= 1e-4; every score finite.

## Gate tier (G11)
Decided only by `scripts/e011_gate.py` (thresholds are first proposals, written without data on the swaps):

| Check | Pass |
|---|---|
| valid | identities (i)-(iv) within limits, every score finite |
| c1 reproduces | recall, prenominal: strict(usual) >= 0.70 and cost(rw) = strict(usual) - strict(rw) >= 0.50 with 95% paired-bootstrap CI lower bound >= 0.30; pair, prenominal: strict(usual) <= 0.20 |

**G11 passes iff valid and c1.** It checks that this script reproduces the finding the swaps are measured against; it
does not decide the verdicts below. A failure of valid or c1 means the script or the session is wrong: **(human)**.

Verdicts, computed by the script and logged for each neutral state X in {blank, other}:
- **separation_X** = cost_X = strict(usual) - strict(sw_X) on recall. *kept* if cost_X <= 0.20 and CI upper <= 0.35;
  *lost* if cost_X >= 0.50 and CI lower >= 0.30; else *partial*.
- **leak_X** = gain_X = strict(sw_X) - strict(usual) on pair. *removed* if gain_X >= 0.40 and CI lower >= 0.25; *not
  removed* if gain_X <= 0.20 and CI upper <= 0.35; else *partial*.
- **Overall: decoupled** iff for some X separation_X is *kept* and leak_X is *removed*. **marker-only** iff separation
  is *kept* for both X but leak is not removed for either. **content** iff separation is *lost* for both X. Anything
  else: **mixed**.

Logged, not decided by a rule: strict, H, answer accuracy, yes-rate and AUC of every condition; the three layer-third
rewinds (cost on recall, gain on pair); rw_R6 on pair; the replacement control.

Paraphrase check, per frame in {predicative, participle}: **robust** iff recall strict(usual) >= 0.70 and cost(rw) >= 0.50
with CI lower >= 0.30, and pair strict(usual) <= 0.20. Logged; it licenses the paper sentence that the finding does not
depend on the caption template only after a test-scene run.

## What each outcome unlocks
- **decoupled:** a test-scene run (seeds 3600-3899, 0.8B on Kaggle fp32 and 4B fp16) of the swap, with rules written
  then; the swap becomes a candidate mitigation and the "not a safe fix" sentence is restated to the reset only.
- **marker-only:** the state's effect is separable, but this swap does not remove the leak; report both, then the layer
  results decide whether a partial swap helps.
- **content:** the state carries the first image's content; the title claim stands, and the paper can say the state is
  not interchangeable between images.
- **mixed:** report intervals; (human) decides the framing.

Cost: a scene is about 110 forward passes per frame-variant group; E010 took 349 s for 30 scenes with a larger grid, so
expect 10-20 minutes on the Apple GPU. No Kaggle quota.

## Disclosure (written before any scored E011 run)
- Known before this was written, on these same scenes (E010, dev seeds 2100-2129): format U recall strict 0.90 usual and
  0.07 rewound (cost 0.83 [0.70, 0.97]); pair strict 0.00 usual; rwB_R6 (= rw_R6 in format U) pair strict 0.97. Also E007
  and E009 on test scenes. The c1 thresholds are therefore not blind to the usual, rw and rw_R6 effects; they are blind to
  every swap (sw_blank, sw_other), every layer-third rewind and every paraphrased frame.
- The hypotheses and the verdict rules were written from the E010 and E009 numbers above and from the `paper_v4_math`
  draft; the swap numbers are unseen.
- Smoke test before this was written: none scored. `g11.py` is written after this README; its identity checks and one
  scene's timing are printed and recorded under Results, with no condition score read.
- Apple GPU (MPS) float32 on a Mac, not the T4 of E007; E010 found MPS and CPU within 2.7e-5 on one prompt.
- `g10.py` and `scripts/e010_gate.py` belong to E010 and are uncommitted when this is written; g11.py imports g10.py, and
  the sha256 of both are stored in the run summary. g10.py must be committed before any Kaggle push of g11.
- 30 dev scenes give intervals of about +/-0.15 on a strict-accuracy difference; the verdicts separate effects near 0 from
  effects near 1, not intermediate ones.

## Results
Run: `code/qwen/g11.py --start 100 --n 30 --route-n 1 --device mps` (Qwen3.5-0.8B float32, Apple GPU, dev seeds
2100-2129, 446 s = 14.9 s per scene), summary `results/qwen/E011/main/g11_summary.json`, log `results/qwen/E011/main.log`.
Gate and verdicts computed by `scripts/e011_gate.py` into `results/qwen/E011/gate.json`. Valid: I11_split 2.5e-5,
I11_noop 0.0, I11_selfstate 0.0, I11_plain 1.7e-5; every score finite; 32 conditions.

Prenominal frame (strict = share of scenes with all four comparisons right; answers = share of right Yes/No answers):

| Arm | Variant | strict | H | answers | yes | AUC |
|---|---|---|---|---|---|---|
| recall | usual | 0.90 | 3.43 | 0.82 | 0.63 | 0.92 |
| | rw (E007 rewind) | 0.07 | -0.14 | 0.48 | 0.88 | 0.48 |
| | sw_blank | 0.67 | 1.99 | 0.70 | 0.58 | 0.80 |
| | sw_other | 0.87 | 3.19 | 0.78 | 0.58 | 0.91 |
| | rw_e (layers 0-7) | 0.07 | 0.07 | 0.51 | 0.88 | 0.51 |
| | rw_m (layers 8-15) | 0.90 | 2.87 | 0.79 | 0.64 | 0.92 |
| | rw_l (layers 16-23) | 0.90 | 3.67 | 0.79 | 0.66 | 0.92 |
| pair | usual | 0.00 | -2.32 | 0.19 | 0.59 | 0.14 |
| | rw | 0.07 | 0.23 | 0.50 | 0.92 | 0.53 |
| | sw_blank | 0.03 | -1.54 | 0.40 | 0.88 | 0.30 |
| | sw_other | 0.03 | -1.89 | 0.29 | 0.61 | 0.19 |
| | rw_e / rw_m / rw_l | 0.07 / 0.00 / 0.00 | 0.07 / -2.46 / -2.47 | 0.49 / 0.25 / 0.21 | | |
| | rw_R6 (reference) | 0.97 | 5.36 | 0.77 | 0.73 | 0.98 |

| Check / verdict | Value [95% CI] | Outcome |
|---|---|---|
| valid | as above | yes |
| c1 recall strict usual / rw cost / pair usual | 0.90; 0.833 [0.700, 0.967]; 0.00 | pass |
| separation, sw_blank (cost) | 0.233 [0.067, 0.400] | partial |
| separation, sw_other | 0.033 [-0.067, 0.133] | kept |
| leak, sw_blank (gain) | 0.033 [0.000, 0.100] | not removed |
| leak, sw_other | 0.033 [0.000, 0.100] | not removed |
| layer thirds, recall cost (e / m / l) | 0.833 [0.700, 0.967] / 0.000 [-0.100, 0.100] / 0.000 [0.000, 0.000] | logged |
| layer thirds, pair gain (e / m / l) | 0.067 [0.000, 0.167] / 0.000 / 0.000 | logged |
| rw_R6, pair gain | 0.967 [0.900, 1.000] | logged |
| paraphrase predicative / participle: rw cost | 0.900 [0.767, 1.000] / 0.800 [0.667, 0.933] | robust / robust |
| paraphrase separation (blank, other) | partial, kept in both frames | logged |
| paraphrase leak (blank, other) | not removed in both frames | logged |

**Decision: G11 passed** (valid, and the script reproduces the rewind cost against which the swaps are measured). The
pre-registered overall verdict is **mixed**: separation is kept for sw_other and partial for sw_blank, and the leak is
not removed for either.

What the run shows, within 30 dev scenes of one model:
- **The state does not need the first image's own content to keep two look-alike images apart.** Swapping in the state of
  an unrelated scene's image leaves the first-image answer almost intact (strict 0.90 -> 0.87, AUC 0.92 -> 0.91). A blank
  image's state keeps most of it (0.67), a state that has read no image keeps none (0.07). Neither H-marker nor H-content
  fits as stated: what the second image needs is a state that has read an image, and a blank image is a weaker such state.
- **Separation lives in the early DeltaNet layers.** Rewinding only layers 0-7 removes it completely (0.90 -> 0.07,
  yes-rate 0.88, AUC 0.51), the same as the full rewind; rewinding only layers 8-15 or 16-23 changes nothing in either arm.
- **The result does not depend on the caption template** (both paraphrased frames reproduce the cost and the zero pair
  accuracy).

**A flaw in the pre-registered leak test, found after the run, that does not change the verdict.** The "removed" rule
required a state swap alone to restore the last image. E009 had already shown that the rewind alone does not do it
(0.8B pair strict 0.05; it also needs the question hidden from the first image, R6, giving 0.93-0.97), so a swap that only
changes the state could not have met it. The leak verdicts above therefore say "a state swap alone does not repair the
last image", which was known for the rewind, not "the leak cannot be separated from the separation". The question that
decides decoupling is whether sw_other + R6 restores the last image (pair) while sw_other keeps the first (recall); that
condition was not run and is not in the pre-registered rules. It is the next experiment.

Limits: dev scenes seen before in other conditions (README Disclosure), 30 scenes, 0.8B only, an Apple GPU, one blank
and one unrelated image per scene. A probe, not paper evidence. Unlocks: a pre-registered test-tier run adding sw_X + R6,
and the layer rewinds, on test seeds at both sizes.

