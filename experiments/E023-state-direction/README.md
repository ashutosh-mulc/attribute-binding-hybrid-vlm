# E023: Is the order mark one common direction in the state? (gate G23)

_Pre-registered 2026-12-23, before any execution of `code/qwen/g23.py`. Do not edit the sections above "Results" after a
run exists._

## Question
Resetting the DeltaNet states at the second image's block start stops "first" and "last" from selecting an image, and
another item's image state brings the effect back (E021 gate, dev). What does the state need to hold? If it is mostly a
mark that reading any image leaves, then the average change that images make to the state should be enough, with the
content of any particular image averaged out.

Prior observation, not a behavioural test: an exploratory analysis in this repository (paper_v4_math T3.d, dev) found that
most of an image's change to the state is common to all images, a blank included.

## Setup (code/qwen/g23.py)
Prompt [chat prefix][image block P][image block Q][question], as E021. S0 is the state after the chat prefix. For a kind x
of donor block, D_x is the mean over 64 donors of (state after chat prefix + donor block) - S0, taken over the recurrent
matrices and the convolution buffer of every DeltaNet layer. All conditions set those states at Q's block start; the
attention cache is never touched.

| Condition | State |
|---|---|
| `usual` | the state P left |
| `rw` | S0 |
| `sw_image` | state after chat prefix + another item's image block (as E021) |
| `mean_nb` | S0 + D_nb: donors are both images of NaturalBench dev rows 0-31 |
| `mean_tw` | S0 + D_tw: donors are the first images of rendered scenes 2000-2063 |
| `mean_text` | S0 + D_text: donors are passages of 8 NaturalBench questions each, from dev rows 32-59 |
| `half_nb`, `double_nb` | S0 + 0.5 D_nb, S0 + 2 D_nb |
| `rand_nb` | S0 + Gaussian noise with, per layer and head, the norm of D_nb (seed 23) |

`rand_nb` shows what a perturbation of the same size does. A random direction is not a neutral baseline, so it is read only
as a check that restoring is specific to D_nb. Logged: cosine of each donor's change with the mean, cosine between the mean
changes of the three kinds, and norms.

## Data
- Gate (dev): twin scenes 2100-2129 and NaturalBench yes/no dev items 60-89, at 4B. No donor is a scored item.
- Test: twin scenes 5200-5499 (never used), 4B. NaturalBench `order[1200:1450]` of the E016 permutation (250 items, never
  scored; shared with E022), 4B float16 and 0.8B float32. Donors are the same dev items in every run.

## Measures and criteria (E019's, as E021)
both, sensitivity and ratio as in E022. **restores**: ratio >= 0.75 with CI lower >= 0.65, and both >= usual both - 0.10.
**does not restore**: ratio <= 0.25 with CI upper <= 0.35. Between the two: **partial**. **removes** (for `rw`): both <=
0.10 and abs(ratio) <= 0.10 with CI inside [-0.15, 0.15].

## Gate G23 (dev)
| Check | Pass |
|---|---|
| valid | identities within DECISIONS.md D17 (I23_noop and I23_zero same route, I23_plain different route), every score finite |
| c1 the model follows the words | usual both >= 0.60 and sensitivity CI lower > 0 |
| c2 the effect to explain is there | `rw` removes and `sw_image` restores |

Judged per job. The mean, half, double and random conditions are logged, not decided. On fail of valid: fix the harness and
rerun at a new revision, recorded below. On fail of c1 or c2 for a job: that job is dropped from the test tier.

## Test tier rules (each job) — fixed now
| Rule | Verdict |
|---|---|
| T0 follows the words | as c1. If not, nothing else is read |
| R0 the reset removes it | `rw` removes. If not, nothing below is read |
| V (only if T0 and R0) | `sw_image`, `mean_nb`, `mean_tw`, `mean_text`, `half_nb`, `double_nb`, `rand_nb`: restores / partial / does not restore |

**Claim rules.**
- "The average change that images make to the state is enough" is written only if `mean_nb` and `mean_tw` restore in every
  test job and `rand_nb` does not restore in any.
- "... and the same holds across modalities" is added only if `mean_text` also restores in every test job.
- If `sw_image` restores but the mean conditions do not, the paper says the mark is not captured by one common direction.
- If `rand_nb` restores, the mean results say nothing about direction, and the paper says so.
- `half_nb` and `double_nb` are reported as a dose response, with no claim of their own.

## Predictions
`mean_nb` and `mean_tw` restore (moderate confidence), `rand_nb` does not, `half_nb` is partial, `double_nb` restores.
`mean_text` restores or is partial (low confidence).

## Cost
About the cost of E021 per item. Gate: about 20 minutes. Test: about 2.5 hours.

## Data handling
As E022 (the same private NaturalBench datasets, deleted after the runs).

## Results
_(none yet)_
