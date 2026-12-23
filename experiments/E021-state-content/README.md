# E021: What carries the order signal, and what must the inherited state have read? (gate G21)

_Pre-registered 2026-12-23, before any execution of `code/qwen/g21.py`. Do not edit the sections above "Results" after a
run exists._

## Question
In E009 to E019 the words "first" and "last" stop selecting an image when the DeltaNet states are reset at the second
image's block start. A DeltaNet layer has two states: the recurrent matrices and a convolution buffer with the last 4
inputs. Every earlier run reset or swapped both. The buffer at that point holds the end of the first block, including its
closing delimiter, so a purely local cue could produce the whole effect. Four questions:
1. Which of the two states carries the signal?
2. What must the source state have read: an image, anything at all, or only delimiters?
3. Would the positions suffice if the first image took as many positions as it has tokens? (M-RoPE gives an image block
   of h x w tokens max(h, w) positions.)
4. Do two **text passages** depend on the state in the same way?

## Setup (code/qwen/g21.py)
Block P, block Q, question. The states are edited at Q's block start, the attention cache never. Conditions are listed in
the script's docstring: for images `usual, rw, rw_rec, rw_conv, sw_image, sw_blank, sw_text, sw_delim, sw_naked, wide,
rw_wide`; for passages `usual, rw, rw_rec, rw_conv, sw_passage, sw_image`. Quadruple rows = the block asked about, columns
= the item's two captions or questions, both orders of the two blocks. Passages contain the two swap-twin captions of a
scene, in a `long` format (three sentences, about as long as an image block, **primary**) and a `short` one (one sentence,
logged and judged separately).

## Data
- Gate (dev): twin scenes 2000-2019 and passages of the same scenes (4B); NaturalBench dev items from index 40 (20 at 4B,
  30 at 0.8B); passages of scenes 2000-2029 (0.8B).
- Test: twin scenes 4300-4599 (never used; E020 takes 4000-4299), passages of the same scenes, and 300 NaturalBench items
  `order[900:1200]` of the E016 permutation (never scored; prepared before the test run).

## Measures and criteria (E019's)
Per item, **both** = H > 0 in the "first" arm and in the "last" arm; **sensitivity** = (H_first + H_last) / 2; **ratio** =
mean sensitivity in a condition / mean sensitivity in `usual`, paired bootstrap (5,000 resamples, seed 2027).
- **loses**: both <= 0.10 and abs(ratio) <= 0.10 with CI inside [-0.15, 0.15] (E019 W1).
- **keeps** (or restores): ratio >= 0.75 with CI lower >= 0.65, and both >= usual both - 0.10 (E019 W2).
- **does not restore**: ratio <= 0.25 with CI upper <= 0.35. Between the two: **partial**.

## Gate G21 (dev)
| Check | Pass |
|---|---|
| valid | identities within DECISIONS.md D17 (I21_noop, I21_parts, I21_shift0 same route; I21_plain different route), every score finite |
| c1 the model follows the words | usual both >= 0.60 and sensitivity CI lower > 0 (passages: the `long` format) |

Judged per job. Logged, not decided: everything else. On fail of valid: fix the harness and rerun at a new revision,
recorded below. On fail of c1 for a job: that job is dropped from the test tier.

## Test tier rules (each job, and each passage format, on its own) — fixed now
| Rule | Verdict |
|---|---|
| T0 follows the words | as c1. If not, nothing else is read |
| R0 the reset removes it | `rw` loses. For images a replication, for passages the question |
| R1 carrier (only if R0) | **recurrent**: `rw_rec` loses and `rw_conv` keeps. **convolution**: `rw_conv` loses and `rw_rec` keeps. **either part keeps it**: both keep. **both parts needed**: both lose. Else **mixed** |
| R1b (only if R0) | does another image's (passage's) state restore it |
| R2 what the source must have read (only if R0) | `sw_blank`, `sw_text`, `sw_delim`, `sw_naked` (passages: `sw_image`): restores / partial / does not restore |
| R3 positions (images, only if R0) | `rw_wide`: restores / partial / does not restore. Read only if `wide` keeps |

## Predictions
R0 passes for images. No confident prediction for passages: they take one position per token, so I expect a weaker
dependence than for images. R1: **recurrent**, with low to moderate confidence; the convolution buffer is a real
alternative. R2: `sw_naked` restores, `sw_delim` does not, `sw_blank` partial (as at 4B in E012 and E017), `sw_text` partial
or restores. R3: `rw_wide` does not restore (low confidence).

## Consequences for the paper, fixed now
**recurrent** keeps the wording "recurrent state". **convolution** replaces it: the claim becomes that the order word is
resolved from a local cue in the convolution buffer, and nothing may call it memory of the first image. The other verdicts
are reported as they are.

## Cost
Gate about 0.4 h on a T4. Test about 3 h, to be re-estimated from the gate's seconds per item.

## Disclosure
Known before writing: E009 to E019 (the joint reset removes it; another image's state restores it; a blank image's state
restores it partly). No experiment has separated the two states, used a state that read text, shifted positions, or
tested passages. `g21.py` has only been compiled; `scripts/e021_rules.py` was tested on constructed inputs only.

## Results (gate, 2026-12-23, dev items; never a paper number)

Kernel `ab-e021-state-gate` (T4, about 26 min). Raw files in `results/qwen/E021/gate/`. **G21 passed** on all five
jobs: identities within D17 limits (worst: 0.047 in float16, different route), every score finite, the model follows
the words on every job. Entries are `both / sensitivity ratio`.

Images:

| condition | nb 0.8B (n=30) | nb 4B (n=20) | twins 4B (n=20) |
|---|---|---|---|
| usual | 0.73 / 1.00 | 0.90 / 1.00 | 0.90 / 1.00 |
| rw | 0.03 / -0.00 | 0.00 / -0.00 | 0.05 / -0.02 |
| rw_rec | 0.43 / 0.43 | 0.65 / 0.27 | 0.70 / 0.24 |
| rw_conv | 0.60 / 0.62 | 0.70 / 0.31 | 0.90 / 0.41 |
| sw_image | 0.73 / 0.94 | 1.00 / 1.00 | 0.95 / 1.03 |
| sw_blank | 0.67 / 0.51 | 0.95 / 0.55 | 0.90 / 0.39 |
| sw_text | 0.03 / 0.12 | 0.80 / 0.58 | 0.40 / 0.29 |
| sw_delim | 0.10 / 0.11 | 0.80 / 0.30 | 0.90 / 0.35 |
| sw_naked | 0.70 / 0.61 | 0.85 / 0.38 | 0.95 / 0.50 |
| wide | 0.73 / 1.02 | 0.90 / 1.01 | 1.00 / 1.00 |
| rw_wide | 0.00 / 0.00 | 0.00 / -0.00 | 0.00 / -0.01 |

Text passages (`long` is primary):

| condition | text 0.8B long (n=30) | text 0.8B short (n=30) | text 4B long (n=20) | text 4B short (n=20) |
|---|---|---|---|---|
| usual | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| rw | 0.00 / 0.02 | 0.00 / -0.09 | 0.00 / -0.05 | 0.00 / -0.01 |
| rw_rec | 0.03 / 0.07 | 0.00 / -0.03 | 0.55 / 0.24 | 0.00 / 0.07 |
| rw_conv | 1.00 / 0.87 | 1.00 / 0.79 | 1.00 / 1.00 | 1.00 / 0.95 |
| sw_passage | 1.00 / 1.26 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.10 |
| sw_image | 0.57 / 0.19 | 0.80 / 0.21 | 1.00 / 0.53 | 1.00 / 0.77 |

Verdicts the test rules would give on dev (descriptive; the rules apply to the test tier):

| job | R0 reset removes | R1 carrier | R1b another restores | R2 sources | R3 rw_wide |
|---|---|---|---|---|---|
| nb 0.8B image | True | mixed | restores | blank partial, text does not restore, delim does not restore, naked partial | does not restore |
| nb 4B image | True | mixed | restores | blank partial, text partial, delim partial, naked partial | does not restore |
| text 0.8B long | True | recurrent | restores | image does not restore |  |
| text 0.8B short | True | recurrent | restores | image does not restore |  |
| text 4B long | True | mixed | restores | image partial |  |
| text 4B short | True | recurrent | restores | image restores |  |
| twins 4B image | True | mixed | restores | blank partial, text partial, delim partial, naked partial | does not restore |

## Gate decision (G21)

Passed on all five jobs (2026-12-23). The test tier runs on fresh data: twin scenes
4300-4599, their passages, and NaturalBench `order[900:1200]`. Jobs are launched one per kernel (text first), so that
a quota cut-off loses at most the job in flight. Cost from the gate: 13 to 15 s per item at 4B, about 9 s at 0.8B,
so about 5 h in all. Note for the paper: dev already shows that the carrier is **mixed** for images and mostly
**recurrent** for passages, so no wording may say "recurrent state" alone for images.

## Results (test tier)

### Passages, 0.8B (run `ab-e021-text-08b`, 2026-12-23, 300 held-out items, float32)
Identities 0.0 (same route), 3.2e-5 (different route). Raw files in `results/qwen/E021/main_text08b/`.

| format | T0 | R0 reset removes | R1 carrier | R1b another passage | R2 another image |
|---|---|---|---|---|---|
| long (primary) | pass | **pass** | **recurrent** | restores | does not restore |
| short | pass | **fail** | not read | not read | not read |

Long format, both / sensitivity ratio [95% CI]: usual 1.00 / 1; rw 0.00 / 0.03 [0.02, 0.03]; rw_rec 0.05 / 0.08
[0.08, 0.09]; rw_conv 1.00 / 0.87 [0.87, 0.88]; sw_passage 1.00 / 1.30 [1.29, 1.32]; sw_image 0.48 / 0.19 [0.18, 0.19].

Short format: rw 0.00 / -0.10 [-0.11, -0.09]. No item is right for both words, but the sensitivity is slightly negative
and passes the -0.10 bound by 0.001, so by the fixed rule R0 is not passed and nothing below it is read for this format.

The prediction for R1 (recurrent) held. The mark depends on the kind of input: an image's state does not bring the word
effect back for passages.

### Passages and twins, 4B (runs `ab-e021-text-4b` and `ab-e021-twins-4b`, 2026-12-23, 300 held-out items each, float16)
Fetched and judged 2026-12-24 with the unchanged `scripts/e021_rules.py`. Both valid: identities 0.0 (same route), at most
0.078 (different route), every score finite. Raw files in `main_text4b/` and `main_twins4b/`.

| job | T0 | R0 reset removes | R1 carrier | R1b another restores | R2 sources | R3 rw_wide |
|---|---|---|---|---|---|---|
| passages long (primary) | pass | **pass** | **mixed** | restores | image partial | |
| passages short | pass | **pass** | **recurrent** | restores | image restores | |
| twin images | pass | **pass** | **mixed** | restores | blank, text, delimiters, naked: all partial | does not restore |

Both / sensitivity ratio [95% CI]:

| condition | passages long | passages short | twin images |
|---|---|---|---|
| rw | 0.00 / -0.04 [-0.05, -0.04] | 0.00 / -0.04 [-0.04, -0.03] | 0.02 / -0.02 [-0.02, -0.02] |
| rw_rec | 0.56 / 0.24 [0.24, 0.25] | 0.00 / 0.07 [0.07, 0.08] | 0.86 / 0.27 [0.25, 0.28] |
| rw_conv | 1.00 / 0.99 [0.99, 0.99] | 1.00 / 0.96 [0.95, 0.96] | 0.97 / 0.43 [0.41, 0.44] |
| another of the same kind | 1.00 / 1.00 [1.00, 1.01] | 1.00 / 1.10 [1.09, 1.11] | 0.99 / 1.03 [1.01, 1.05] |
| sw_image (passages) | 1.00 / 0.53 [0.52, 0.54] | 1.00 / 0.79 [0.78, 0.80] | |

Twin images only: sw_blank 0.92 / 0.41, sw_text 0.63 / 0.31, sw_delim 0.97 / 0.35, sw_naked 0.95 / 0.54, wide 0.97 / 0.97,
rw_wide 0.01 / -0.01. The prediction for R1 (recurrent) failed for images and for long passages at 4B. By the consequence
fixed above, "mixed" is reported as it is, and the paper may not say "recurrent state" alone for images.

Not run yet: the two NaturalBench jobs (`ab-e021-nb-4b`, `ab-e021-nb-08b`).
