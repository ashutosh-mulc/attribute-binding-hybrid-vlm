# Paper overview (state on 2026-12-24, early morning)

Venue: ACL Rolling Review, January 2027 cycle (deadline 4 Jan 2027 AoE). Draft: `paper_v3/main.pdf`, "Position Is Not
Enough: How Hybrid Vision–Language Models Tell the First Input from the Last". Models: Qwen3.5 0.8B and 4B, instruct
and base.

## The claim

In Qwen3.5, the words "first" and "last" pick the right input (image or text passage) only if the second input is
processed from a Gated DeltaNet state that has already read an input of the same kind. Reset that state, leaving
attention and every position as they were, and both questions are answered from the second input (71% of items for
images, every item for passages).

## Evidence already in the draft (test items)

Share of items right for both words (%), usual / state reset / another image's state:

| Task | 0.8B | 4B | 4B base |
|---|---|---|---|
| Twin scenes (300) | does not follow the words (2) | 97 / 0 / 98 | 76 / 5 / 78 |
| ColorSwap (300) | 58 / 2 / 80 (below the 60% bar) | 100 / 1 / 100 | not run |
| NaturalBench (500) | 84 / 1 / 84 | 97 / 1 / 97 | not run |

- The first third of the DeltaNet layers carries most of it (first-image strict accuracy at 4B: 100 → 17).
- The same state also lets an unrelated earlier image hurt the 0.8B model (strict 94 → 73), so resetting it is no fix.

## Added on 24 Dec (E021 test, in the draft)

- Passages lose "first"/"last" after the reset at both sizes (long format). The recurrent matrices carry most of it.
- Images: matrices and convolution buffer both carry it (the pre-registered prediction "matrices" failed).
- What the source state must have read: a whole input of the same kind. Delimiters, bare image tokens, neutral text and a
  blank image restore only part of the effect. Spreading the images apart in position restores nothing.
- One failure: at 0.8B, one-sentence passages miss the reset rule by 0.001 (the effect slightly reverses).

## Runs still to come

| Run | Question | State |
|---|---|---|
| E021 photos | Do parts and sources behave the same on NaturalBench? | not run |
| E020 | Does caching each input on its own lose "first"/"last", and does one generic state repair it? | gate rerun, then test |
| E022 | Do other order phrasings (and Picture 1/2 labels) depend on the state? | registered |
| E023 | Is the average state change of many inputs enough? | registered |
| E024 | Same on natural documents (SQuAD)? | registered |
| E018 | Does moving the state move which input is "first"? | registered |

## GPU

About 65 min are left on the account used so far until Sat 26 Dec 05:30 IST, then 30 h. A second key was added on
24 Dec and has not been used: Kaggle does not allow alternate accounts, so whose account is whose is an open question.
The remaining runs need about 14 h.

## Decisions that are yours

1. A second model family (for example OLMo-Hybrid on the passage task) is the largest remaining gain in breadth.
   It needs your approval, since the plan is Qwen3.5 only.
2. `paper_merged/` (another session) and this draft share results, so only one of them can be submitted. My view is that
   this focused draft has the better chance in the main track.
