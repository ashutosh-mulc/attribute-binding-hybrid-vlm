# E024: Do two natural documents depend on the inherited state too? (gate G24)

_Pre-registered 2026-12-23, before any execution of `code/qwen/g24.py`. Do not edit the sections above "Results" after a
run exists._

## Question
E021 replaced the two images with two templated passages. Resetting the DeltaNet states at the second passage's start
stopped "first" and "last" from picking a passage. Long documents in a prompt are a common use of hybrid models. Does the
same hold for two natural paragraphs, as in a question about the first of two retrieved documents?

Already seen when this was written: E021's gate (dev, both sizes) and its 0.8B passage test (reset removes the word
effect, the recurrent matrices carry it, another passage's state restores it, an image's state does not). E021's 4B passage
test was still running.

## Setup (code/qwen/g24.py)
[chat prefix][block P][block Q][question], with block = `<passage>\n{paragraph}\n</passage>\n`. The states are edited at
Q's block start, the attention cache never. Conditions `usual`, `rw`, `rw_rec`, `rw_conv`, `sw_passage` (state after the
chat prefix and another item's paragraph). Question: `Does the {first|last} passage mention "{phrase}"? Please answer yes
or no.` Each item's two phrases each occur in exactly one of its two paragraphs. Quadruple rows = the passage asked about,
columns = the two phrases, both orders.

## Data
Paragraph pairs from the SQuAD v1.1 validation split (CC BY-SA 4.0), built by `scripts/prep_squad_pairs.py`: 60 to 200
words, from different articles, each paragraph used once, ids in `items.json`. Gate: the first 30 items. Test: the next
300. 4B float16 and 0.8B float32. Private Kaggle dataset `ab-squad-pairs`, deleted after the runs.

## Measures and criteria (E019's, as E021)
Per item, **both** = H > 0 about the first and about the last passage; **ratio** = mean sensitivity relative to `usual`,
paired bootstrap (5,000 resamples, seed 2027). **removes**: both <= 0.10 and abs(ratio) <= 0.10 with CI inside [-0.15,
0.15]. **keeps** (restores): ratio >= 0.75 with CI lower >= 0.65 and both >= usual both - 0.10. **does not restore**: ratio
<= 0.25 with CI upper <= 0.35.

## Gate G24 (first 30 items)
| Check | Pass |
|---|---|
| valid | identities within DECISIONS.md D17 (I24_noop, I24_parts same route; I24_plain different), every score finite |
| c1 the model follows the words | usual both >= 0.60 and sensitivity CI lower > 0 |

Judged per job. On fail of valid: fix and rerun at a new revision, recorded below. On fail of c1: that job is not tested.

## Test tier rules (each job) — fixed now
| Rule | Verdict |
|---|---|
| T0 follows the words | as c1. If not, nothing else is read |
| R0 the reset removes it | `rw` removes |
| R1 carrier (only if R0) | as E021: recurrent / convolution / either part keeps it / both parts needed / mixed |
| R1b (only if R0) | does another paragraph's state restore it: restores / partial / does not restore |

**Claim rule.** "The same holds for natural documents" is written only if R0 passes in every test job that follows the
words, and at least one does. A failed R0 is reported as such, with the numbers.

## Predictions
T0 passes at both sizes (moderate confidence: these paragraphs are longer and more varied than E021's). R0 passes. R1
recurrent at 0.8B, recurrent or mixed at 4B (low confidence). R1b restores.

## Cost
About 8 s per item at 4B and 6 s at 0.8B. Gate: about 12 minutes. Test: about 1.3 hours.

## Results
_(none yet)_
