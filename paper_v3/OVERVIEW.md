# Paper overview (state on 2026-12-23, midday)

Venue: ACL Rolling Review, January 2027 cycle (deadline 4 Jan 2027 AoE). Draft: `paper_v3/main.pdf`, "Position Is Not
Enough: How Hybrid Vision–Language Models Tell the First Image from the Last". Models: Qwen3.5 0.8B and 4B, instruct
and base.

## The claim

In Qwen3.5, the words "first" and "last" pick the right image only if the second image is processed from a Gated
DeltaNet state that has already read an image. Reset that state, leaving attention and every position as they were, and
both questions are mostly answered from the second image.

## Evidence already in the draft (test items)

Share of items right for both words (%), usual / state reset / another image's state:

| Task | 0.8B | 4B | 4B base |
|---|---|---|---|
| Twin scenes (300) | does not follow the words (2) | 97 / 0 / 98 | 76 / 5 / 78 |
| ColorSwap (300) | 58 / 2 / 80 (below the 60% bar) | 100 / 1 / 100 | not run |
| NaturalBench (500) | 84 / 1 / 84 | 97 / 1 / 97 | not run |

- The first third of the DeltaNet layers carries most of it (first-image strict accuracy at 4B: 100 → 17).
- The same state also lets an unrelated earlier image hurt the 0.8B model (strict 94 → 73), so resetting it is no fix.

## Runs still to come

| Run | Question | State |
|---|---|---|
| E021 test | Recurrent matrices or convolution buffer? What must the source state have read? Do text passages behave the same? | passages running, twins next, photos after 26 Dec |
| E020 | Does caching each image on its own lose "first"/"last", and does one generic state repair it? | dev suggests yes, partly; gate rerun and test after 26 Dec |
| E018 | Does moving the state move which image is "first"? | test after 26 Dec |

Dev results are never paper numbers. On dev, text passages also lose "first"/"last" after the reset, and for images
both parts of the state matter.

## GPU

About 4.1 h were left at 11:35 IST on 23 Dec (being used by E021). 30 h return on Sat 26 Dec 05:30 IST. The remaining
runs need about 15 h.

## Decisions that are yours

1. A second model family (for example OLMo-Hybrid on the passage task) is the largest remaining gain in breadth.
   It needs your approval, since the plan is Qwen3.5 only.
2. `paper_merged/` (another session) and this draft share results, so only one of them can be submitted. My view is that
   this focused draft has the better chance in the main track.
