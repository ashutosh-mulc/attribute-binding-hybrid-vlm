# Control runs, registered on 1 January 2027 before the first run

New file `src/order_in_state/control.py`. No other file changes. Same pairs, questions and words (*first*, *last*) as the run of all combinations, 200 pairs, float32.

## 1. Does removing the marks only damage the inputs?

The paper finds that without marks less of the order signal is left than the midpoint between the usual pass and the pass with exchanged marks, and calls this gating.
A reviewer notes that any harm done by the edit would look the same. On photographs, content questions suffer at 4B and 9B when the second input reads the state after the chat prefix.

Control: **both inputs read the state that one and the same unrelated input leaves** (`foreign`). This also treats the two alike, so it also removes the marks, but each input has a realistic past. The question's state is that of the usual pass (`kept`), for content also the recomputed one (`free`).

- **Code check:** putting every token's own entries back must give the usual answer. If the largest difference exceeds 0.05 logits, the run is not read.
- **Content kept:** accuracy on content questions under `foreign free` at most 5 points below the usual pass, lower end of the interval above -10 points.
- **Gate:** signal under `foreign kept` minus the midpoint of the usual pass and the pass with exchanged marks, both measured in this run. Holds if the interval lies below zero.

What follows for the paper:
- Gate holds and content is kept: gating is not damage in that row. 
- Content kept, no gate: the word gating is dropped for that row, and from the abstract if this happens on photographs at 4B or 9B.
- Content not kept: the row cannot tell. The paper says so.

## 2. Is one shared shift in the stored entries enough?

So far this was tested on drawn scenes after a reset, which also takes the first input out of the question's state. There even an image's own entries gave back only half of the word use. Here the question keeps its usual state, so own entries give back everything, and a shared shift can be judged by itself.

`shift`: marks removed, question's state kept, and the question sees the second input's keys and values moved by one vector per layer and head, the average change over the other half of the pairs. `random`: random vectors of the same length. Rule of the paper: restores at 0.75 or more of the signal (interval above 0.65) with at most 10 points fewer pairs right for both words, does not restore at 0.25 or less (interval below 0.35), partial in between.

## 3. Does an average past work on photographs and paragraphs?

`mean free`: the second input reads the average state that 200 first inputs of the other half leave. Same rule.

Order of importance: photographs at 4B and 9B, then paragraphs at 4B and 9B, then 0.8B, 2B and Olmo Hybrid.

## Changes on 1 January, 16:50, still before any run with more than two pairs

Two test runs with two pairs each (0.8B, photographs and the phrase question) had been seen. They hinted that `foreign` may leave more signal than `reset` and may itself cost content at 0.8B, since one unrelated input then stands before both.

- **Added `mean both`:** both inputs read the average state of 200 first inputs of the other half. This is a past without the content of one input. It is read by the same rules as `foreign`. If the two disagree, both are reported, and the claim must hold in both.
- **Content is judged under the same edit as the signal** (`kept`). The recomputed state is reported next to it.
- **The lean to the later input** is compared with its midpoint too. The paper says that without marks it lies above. This is now checked with the question's state kept.
- **Text hybrids** (Olmo Hybrid, Granite) run the same conditions with saved caches. There is no recomputed state for them.

If the signal under `foreign` and `mean both` is at the midpoint while `reset` stays below it, the finding becomes: an input needs some past to be read in full, and marks otherwise add their own share only.

## 4. A Mamba-2 hybrid on natural data

Granite 4.0-H 1B follows both words on 58 and 52 % of pairs, below the limit of 60 %, so it was not read. We now run Granite 4.0-H Micro (3B), Tiny (7B, mixture of experts) and Small (32B, mixture of experts) on both SQuAD questions, 200 pairs, with the existing code for all combinations (`combos`), the place of the mark (`locate`) and the control above.

- All three are reported, whatever they show. A model is read where it follows both words on at least 60 % of pairs and the interval of the signal lies above zero.
- **What would support the paper:** the marks carry the largest share of the reversal, a reset leaves a signal within 0.10 of zero (interval within 0.15), another paragraph's state restores it (0.75 or more, interval above 0.65).
- If the marks do not lead in a Mamba-2 hybrid that follows the words, the abstract keeps its limit to Gated DeltaNet hybrids and the result goes into the main text.

## Addition, 1 January 2027, evening, before any result of these runs was seen

Runs with inputs computed apart show that right answers about content can fall because the model says yes less often, while a statement that is true of an input still scores above one that is true of none. For content we therefore also report the share of all comparisons of a true and a false statement in which the true one has the higher score for yes, from the stored margins. The accuracy rule above is unchanged and stays the gate. If the two disagree, both are reported.

## Outcome, 2 January 2027

Gate of part 1: does not hold in any of the 14 rows that follow the words, with `foreign` and with `mean both`. The word gating is dropped. Numbers and the other parts: RESULTS_LOG.md, entry of 2 January, 11:20, and Table 2 of the paper. The sum of the effects of the two pasts was noticed after the runs.
