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
