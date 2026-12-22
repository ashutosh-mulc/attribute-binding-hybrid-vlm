# E016: Is the inherited DeltaNet state needed to tell two real photos apart? (NaturalBench; gate G16)

_Pre-registered 2026-12-22, before any model output on NaturalBench. Do not edit the sections above "Results" after a
run exists._

## Question
On twin scenes (E009, E012) and ColorSwap (E014) the second of two look-alike images needs an inherited state that has
read an image; with the reset, the model cannot say which image a question is about. Does this need look-alike
images? NaturalBench (Li et al., NeurIPS 2024; BaiqiL/NaturalBench, Apache-2.0; photos from Flickr30K and DOCCI) pairs
two **different real photos** with two yes/no questions whose answers are opposite on the two photos. It does not test
attribute binding; it tests whether the model answers from the right one of two real photos.

## Data (scripts/prep_naturalbench.py)
Yes/no items only (1,450 of 1,900; every one has the answer pattern Q0: Yes/No, Q1: No/Yes, checked). Fixed permutation
(numpy RandomState(16)): **dev** = first 100, **test** = next 500, the rest unused; indices in `split_indices.json`.
Images shrunk with the aspect ratio kept (longest side 448 px). 7 questions contain non-ASCII characters (kept).

## Setup (code/qwen/g16.py)
Two adaptations from the synthetic runs, because about a third of the questions say "the image" or "the scene":
each prompt names the image: `Answer about the first image only. {q} Please answer yes or no.` (recall) and
`Answer about the last image only. {q} ...` (single image, pair, harm). Arms and interventions as E013/E014.
Kaggle T4; Qwen3.5-0.8B float32 (gate and test), Qwen3.5-4B float16 (test).

## Measure
**Primary: pairing (H > 0).** The two questions differ in content and difficulty, so the question-preference term B is
large for reasons unrelated to which image is read, and strict accuracy (H > max(|A|, |B|)) would mostly measure question
difficulty. Strict accuracy, answer accuracy and yes-rate are reported alongside. (The twin scenes and ColorSwap use
minimal caption pairs, where strict accuracy is the right measure.)

## Gate tier G16 (dev, 100 items, 0.8B)
| Check | Pass |
|---|---|
| valid | identities within DECISIONS.md D17, every score finite |
| c1 the model matches single photos to questions | alone pairing >= 0.70 |
| c2 the first photo is answerable with the other second | recall usual pairing >= 0.65 |
G16 passes iff valid, c1, c2. It checks that the measurement works on these photos, not the outcome. Logged: the reset
cost and everything else. On fail of c1/c2: (human) — 0.8B cannot do this task reliably; try 4B at the test tier only.

## Test tier (500 items, both sizes, after G16) — rules fixed now
| Rule | Pass / verdict |
|---|---|
| N0 readable | alone pairing >= 0.70 |
| N1 the reset costs the first-photo answer | pairing usual - rw: **costs** if CI lower >= 0.10; **no cost** if CI upper <= 0.10; else inconclusive |
| N2 another image's state keeps it (only if N1 = costs) | usual - sw_other <= 0.10 with CI upper <= 0.15 |
| N3 cost of an unrelated earlier photo | alone - harm usual: costs / no cost / inconclusive as N1 |
| N4 the other photo shown first captures the last-photo answer | pair usual pairing <= alone pairing - 0.15 |
Both outcomes of N1 are results: **costs** extends the separation finding to real photos; **no cost** means the state is
needed only when the two images look alike, which the paper then states.

## Cost
About 10 s per item at 0.8B and 15 s at 4B: gate 20 min; test 1.5 h + 2 h.

## Disclosure
Nothing was scored on NaturalBench before this was written. Read before writing: the dataset card, answer patterns,
question endings, how many questions refer to "the image", and image sizes of the first 40 items; no image was viewed.
The thresholds follow the ColorSwap results in spirit but use pairing, chosen for the reason above before any output.

## Results
### Gate G16 (dev, 100 items, 0.8B float32, Kaggle T4, run ab-e016-naturalbench-gate, revision 7d7f4e7)
`results/qwen/E016/gate/out/g16_summary.json`, computed by `scripts/e016_rules.py` into `results/qwen/E016/gate.json`.
Valid: identities <= 3.8e-5 (D17), every score finite; 763 s.

| Check | Value | Pass |
|---|---|---|
| c1 single photo: pairing | 0.90 (strict 0.40) | yes |
| c2 first photo, other second: pairing | 0.89 (strict 0.42) | yes |

**Decision: G16 passed.** Logged (dev, not evidence): reset of the inherited state, first-photo pairing 0.89 -> 0.21
(0.68 [0.56, 0.79]; strict 0.42 -> 0.00), another photo's state 0.85; unrelated earlier photo: no cost (-0.01); the
other photo shown first does not capture the last-photo answer (pair pairing 0.88 vs alone 0.90).

### Test tier, 0.8B float32 (500 items, Kaggle T4, run ab-e016-naturalbench-08b, revision 2ac0c80)
`results/qwen/E016/main_08b/out/g16_summary.json`, rules by `scripts/e016_rules.py` into `results/qwen/E016/rules_08b.json`.
Valid: identities <= 4.6e-5 (D17), every score finite.

| Rule | Value [95% CI] | Verdict |
|---|---|---|
| N0 | alone pairing 0.918 (strict 0.48) | readable |
| N1 | first-photo pairing 0.910 -> 0.174 after the reset, cost 0.736 [0.686, 0.784] | **costs** |
| N2 | another photo's state 0.906, cost 0.004 [-0.012, 0.020] | **keeps** |
| N3 | unrelated earlier photo: cost -0.002 [-0.016, 0.012] | no cost |
| N4 | last-photo pairing with the other photo first 0.876 vs alone 0.918 | no capture |

The separation finding extends to real photos that do not look alike. After the reset pairing is below 0.5: the answer
follows the last photo whichever photo is asked about (last-photo pairing stays 0.82).

### Test tier, 4B float16 (500 items, Kaggle T4, run ab-e016-naturalbench-4b, revision 878826a)
`results/qwen/E016/main_4b/out/g16_summary.json`, rules in `results/qwen/E016/rules_4b.json`. Valid: identities
<= 0.063 (float16, D17 different route), every score finite.

| Rule | Value [95% CI] | Verdict |
|---|---|---|
| N0 | alone pairing 0.982 (strict 0.65) | readable |
| N1 | first-photo pairing 0.986 -> 0.082 after the reset, cost 0.904 [0.874, 0.932] | **costs** |
| N2 | another photo's state 0.984, cost 0.002 [-0.008, 0.012] | **keeps** |
| N3 | unrelated earlier photo, cost -0.004 [-0.018, 0.010] | no cost |
| N4 | last photo with the other shown first 0.976 vs alone 0.982 | no capture |

Same verdicts as 0.8B, with a larger reset cost.
