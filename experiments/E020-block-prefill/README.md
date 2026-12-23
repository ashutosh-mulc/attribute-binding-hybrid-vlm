# E020: Independent block prefill in a hybrid decoder, and a one-state repair (gate G20)

_Pre-registered 2026-12-23, before any execution of `code/qwen/g20.py`. Do not edit the sections above "Results" after a
run exists._

## Question
E009 to E019: in Qwen3.5 the words "first" and "last" select an image only if the second image starts from a DeltaNet
state that has read an image. A serving system that caches or prefills image blocks independently of their position
would start every block from a state that has read no image (LinearKV, arXiv 2608.11231, starts each cached chunk from an
empty state, for text). Does independent block prefill therefore break ordinal reference while keeping content reading,
and does starting every later block from **one** fixed generic state repair it?

## Conditions
A block is one image with its delimiters (format U) or `Picture k: ` plus the image (format L). In every condition
except `full`, a block is processed on its own: its attention sees only the chat prefix and itself, at the positions it
has in the real prompt. The question reads the attention entries of the prefix and all blocks, plus the DeltaNet state
at the end of the last block.

| Condition | DeltaNet state a block starts from |
|---|---|
| full | ordinary forward pass (state and attention run through all blocks) |
| empty | nothing (no state, no prefix), as LinearKV caches chunks |
| prefix | the state after the chat prefix |
| warm | block 1 as in `prefix`; every later block from one generic state (chat prefix + one fixed photo) |
| count | block k from chat prefix + (k-1) fixed photos (differs from `warm` only with 3 images) |
| chain | the state the previous block left (state chained, attention not) |

## Tasks (quadruple: row = image asked about, column = the item's two questions or captions)
- **ref** (2 images): both images of an item, so only the order word says which one is meant. Format U asks first,
  second, last; format L asks `Picture 1` / `Picture 2`.
- **content** (2 images): one image of the item plus an unrelated filler; the question's content identifies the image.
- **ref3** (3 images): the item's two images at slots (1,2), (1,3), (2,3), a filler at the third slot.
- **alone**: the single image.

## Data
- NaturalBench yes/no (private Kaggle copy): gate on dev items from index 10; test on 300 **fresh** items
  (`order[600:900]` of the E016 permutation, never scored).
- Twin scenes: gate on DEV seeds 2000-2019; test on seeds 4000-4299, never used before.
- Donor photos for the `warm` and `count` states: NaturalBench dev items 0 and 1, image 0, fixed now.

## Measures (per item)
**both** = both slots answered about the named image (H > 0 at both). **content** = the target read correctly at both
slots. **sensitivity** = (H_first + H_second) / 2, how far the order word moves the answer (E019). **sensitivity ratio**
= mean sensitivity in a condition divided by mean sensitivity in `full`, paired bootstrap.

## Gate G20 (dev; jobs: 0.8B NaturalBench 30 items, 4B NaturalBench 20, 4B twins 20)
| Check | Pass |
|---|---|
| valid | identities within DECISIONS.md D17 (I20_ids, I20_assemble same route; I20_batch, I20_plain, I20_rwmask different routes), every score finite |
| c1 the full pass resolves order words | ref both, `full` >= 0.60 |
| c2 the full pass reads content | content, `full` >= 0.60 |

Logged, not decided: every other condition. On fail of valid: fix the harness and rerun at a new revision, recorded
below. On fail of c1 or c2 for one job: that job is dropped from the test tier.

## Test tier (300 items per run: 0.8B NaturalBench, 4B NaturalBench, 4B twins; 3 images on 150) — rules fixed now
95% paired bootstrap over items (5,000 resamples, seed 2027). Each run is judged on its own.

| Rule | Pass / verdict |
|---|---|
| F0 measurable | `full`: ref both >= 0.60 and content >= 0.60. If not, F1-F4 do not apply |
| F1 independent prefill loses the reference (`prefix` and `empty`, separately) | both <= 0.10 and abs(sensitivity ratio) <= 0.10 with CI inside [-0.15, 0.15] (E019 W1) |
| F2 content is kept | content, full - condition <= 0.10 with CI upper <= 0.15 |
| F3 one generic state repairs it (`warm`) | sensitivity ratio >= 0.75 with CI lower >= 0.65, and both >= `full` both - 0.10 (E019 W2) |
| F4 labels (`prefix`, format L) | loss of both against `full`: **labels repair** if <= 0.10 with CI upper <= 0.15; **do not repair** if CI lower >= 0.30; else partial. Not measurable if `full` labels both < 0.60 |
| F5 first against a later image, 3 images (`warm`; slots 12 and 13) | loss of both against `full` <= 0.10 with CI upper <= 0.15, where `full` both >= 0.60 |
| F6 second against third (`warm`; slots 23) | **ordered** if the loss passes the F5 bound; **not ordered** if CI lower >= 0.30; else partial |
| F7 second against third with counted states (`count`) | **repaired** if the loss passes the F5 bound; **not repaired** if CI lower >= 0.30; else partial |

## Predictions
F1, F2 and F3 pass on all three runs. F4: "do not repair" at 0.8B; no prediction at 4B. F5 passes. F6 "not ordered"
(moderate confidence: one generic state only says "something came before"). F7: no prediction.

## Cost
Gate about 0.5 h on a T4 including two model downloads. Test about 1 h (0.8B) and 2 h per 4B run, to be re-estimated
from the gate's seconds per item.

## Disclosure
The hypothesis comes from E009 to E019, some of it post hoc (see E019). `g20.py` has never been executed (it was only
compiled), and `scripts/e020_rules.py` was tested on constructed inputs only. No output of any of these conditions has
been seen. The nearest earlier condition is the rewind of E012 (`rw`), in which the second block's attention could still
see the first; `prefix` also cuts that.

## Results (gate run 1, 2026-12-23, dev items; never a paper number)

Kernel `ab-e020-block-gate` (T4, about 25 min). Raw files in `results/qwen/E020/gate/`. **c1 and c2 pass on all three
jobs. `valid` fails on the two 4B jobs**: I20_assemble differs by 0.0156 (one float16 step), over the 1e-3 limit for
computations on the same route. Cause: the check joined the block entries of the full pass to prefix entries computed
in a separate pass over the prefix alone, so it was not the check described ("slices of the full pass"). Dev values
below are descriptive. Entries are `both` / sensitivity ratio (2 images), and `both` for 3 images.

| condition | 0.8B nb (n=30) | 4B nb (n=20) | 4B twins (n=20) |
|---|---|---|---|
| full | 0.87 / 1.00 | 0.90 / 1.00 | 0.95 / 1.00 |
| empty | 0.10 / -0.00 | 0.00 / -0.00 | 0.20 / 0.01 |
| prefix | 0.00 / -0.02 | 0.00 / -0.00 | 0.10 / 0.00 |
| warm | 0.83 / 0.74 | 0.90 / 0.59 | 0.90 / 1.06 |
| chain | 0.83 / 0.76 | 0.80 / 0.47 | 0.15 / 0.33 |

Content reading (`content`): 0.8B nb full 0.87, empty 0.87, prefix 0.90; 4B nb full 1.00, empty 1.00, prefix 1.00; 4B twins full 1.00, empty 1.00, prefix 1.00.

Three images, `both` (pairs of slots):

| pair / condition | 0.8B nb (n=15) | 4B nb (n=10) | 4B twins (n=10) |
|---|---|---|---|
| 12 full | 0.80 | 0.90 | 1.00 |
| 12 prefix | 0.00 | 0.00 | 0.00 |
| 12 warm | 0.87 | 0.90 | 1.00 |
| 12 count | 0.80 | 0.90 | 1.00 |
| 13 full | 0.73 | 1.00 | 1.00 |
| 13 prefix | 0.00 | 0.00 | 0.10 |
| 13 warm | 0.80 | 0.80 | 0.40 |
| 13 count | 0.80 | 0.80 | 1.00 |
| 23 full | 0.80 | 1.00 | 1.00 |
| 23 prefix | 0.00 | 0.00 | 0.00 |
| 23 warm | 0.00 | 0.10 | 0.00 |
| 23 count | 0.40 | 0.40 | 0.50 |

## Gate decision (G20)

Run 1: **failed** on `valid` (above). Following the rule fixed before the run (fix the harness
and rerun at a new revision), `g20.py` now cuts the prefix entries from the full pass for I20_assemble, and reports
the separately computed prefix as a new identity, I20_prefix, under the looser different-route limit. No experimental
condition changes. Rerun recorded below.
