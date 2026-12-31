# Results log: how hybrid models keep track of input order

Every result goes here, good or bad. Newest section last. S = marks (states the inputs start from), A = attention between inputs,
P = positions, Q = state the question starts from. Shares are per cent of the full reversal, +- half the 95 % interval.

## Rules, written 31 Dec 2026, 20:40, before any full 4B or 9B result of the combination runs

1. A model is read on a dataset only if its accuracy on *first* and on *last* each has a 95 % interval above 60 % (chance 50).
2. "The marks lead" needs the interval of S above 50 %.
3. "The question's state matters" needs the interval of Q above 10 %.
4. "The routes add up" needs the largest departure from addition below 10 % of the signal.
5. The check that all four exchanged equals the reversed prompt must hold within 0.05 logits, or the run is not used.
6. "One borrowed state brings order back" needs, for two inputs read apart, a gain over *apart* whose interval is above 0.
   For 4 and 8 inputs the theory predicts that counted states beat one state. If not, that prediction failed and is reported.
7. A result that goes against a sentence of the draft changes that sentence. It is not only logged.
8. New runs only if their outcome could change a claim. Runs stop on the night of 2 January.

## 31 Dec 2026, Kaggle T4, notebook `ois-combos-pilot`

| Model, data | Pairs | Right, first / last | S | A | Q | All exchanged | Check | Read? |
|---|---|---|---|---|---|---|---|---|
| Granite 4.0-H 1B, SQuAD phrase question | 200 | 53 / 76 | 61+-3 | -1+-1 | 39+-3 | -100 | 0.000 | no, does not follow *first* |
| Granite 4.0-H 1B, SQuAD reader question | 200 | 50 / 66 | 54+-3 | 0+-1 | 46+-3 | -100 | 0.000 | no, does not follow *first* |
| OLMo-Hybrid 7B, SQuAD phrase question | 24 | 78 / 79 | 57+-5 | 1+-2 | 41+-6 | -100 | 0.075 | pilot only, float16 |
| OLMo-Hybrid 7B, SQuAD reader question | 24 | 68 / 72 | 48+-5 | 2+-2 | 50+-5 | -100 | 0.050 | pilot only, float16 |

- Granite was scored before rule 1 was written down here. The rule is the draft's own ("read only if it follows order words"),
  the 60 % line is the one already used in the package's report.
- **Reading.** On text written by people the question's state carries much of the order. The draft already says so for
  Qwen3.5 4B and 9B on SQuAD, so no sentence changes. The older `latest_main.tex` says the opposite for template passages
  (Q 0 to 5 %), so its sentence must not be carried over to text in general.
- **Failed in this notebook:** all Qwen3.5 runs (memory bug, fixed), Qwen3-VL 2B (attention exchange, bug fixed).

## 31 Dec 2026, Kaggle T4, notebook `ois-combos-fast`, first part

Fast DeltaNet kernel (flash-linear-attention 0.6.2) against plain PyTorch, float32: same answers within 0.0001 logits at 0.8B and
2B, 10 to 17 % faster for the whole model. On the A6000 the relative difference is 2e-03. Decision: plain version on H100 and A6000.

## 1 Jan 2027, 02:30, Kaggle T4, notebook `ois-combos-qwen` (plain kernel, float32)

*Follows* = the draft's measure (share of pairs with H > 0 for both *first* and *last*). *Right* = plain accuracy, chance 50.

| Model, data | Pairs | Follows | Right | S | A | P | Q | Departure from addition | Check |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5 0.8B, DOCCI | 200 | 100 | 73 | 94+-1 | 2+-1 | -1+-1 | 4+-1 | 1 | 0.000 |
| Qwen3.5 2B, DOCCI | 200 | 100 | 81 | 91+-1 | 5+-1 | -1+-1 | 5+-1 | 1 | 0.000 |
| Qwen3.5 0.8B, SQuAD phrase | 200 | 70 | 57 | 71+-2 | 4+-1 | 4+-1 | 21+-2 | 1 | 0.000 |
| Qwen3.5 2B, SQuAD phrase | 200 | 93 | 64 | 67+-2 | 7+-1 | 4+-1 | 22+-2 | 1 | 0.000 |
| Qwen3.5 0.8B, SQuAD reader question | 200 | 59 | 56 | 59+-3 | 4+-1 | 2+-1 | 35+-3 | 1 | 0.000 |
| Qwen3.5 2B, SQuAD reader question (stopped at 93 %) | 199 | 55 | 60 | 62+-3 | 5+-1 | 3+-1 | 29+-3 | 1 | 0.000 |

One route at a time, 0.8B, SQuAD phrase, eight order words: marks removed **12+-4** left, another past 98+-5, attention cut 87+-3.

**Correction to rule 1.** Rule 1 above misquoted the draft. The draft's rule (Setup, "Rules") is: a model follows the words if at
least 60 % of items have H > 0 for both words. H cancels a preference for *yes* or *no*. Plain accuracy does not. This was
noticed after these numbers were seen, so both readings are kept:
- plain accuracy above 60 % for each word: only the two DOCCI rows pass.
- the draft's rule: both DOCCI rows and both phrase rows pass. The reader-question rows (59, 55) and Granite (58, 52) do not.
The routes' shares do not depend on this choice. They use sums in which the yes/no preference cancels.

**Why accuracy looked weak.** 0.8B on DOCCI is right on 99.9 % of the questions whose answer is *no* and on 45 % of those whose
answer is *yes*. The same question asked in both orders moves the right way in 97.5 to 100 % of cases at both sizes.

**Failed expectations**
- I expected the phrase question to make small models accurate on SQuAD. It did not in plain accuracy (57 and 64 %).
- "The marks are needed" was written as "within 0.07 of zero in every row". The 0.8B phrase row leaves 0.12 and misses the
  removal rule (0.10). If that row enters the paper, the sentence has to say so.

## Registered 1 Jan 2027, 02:45, before the run: is it text, or is it length?

On passages (98 tokens) the question's state carries 21 to 35 %, on photographs (196 tokens) 4 to 5 %. Same first 100 DOCCI pairs,
shown at 224 px (49 tokens) and 672 px (441 tokens), 0.8B and 2B, 16 combinations, float32 (2B at 672 px: first 50 pairs).
- If Q at 49 tokens has an interval above 10 % at either size, the draft's "on text the question's state matters" must be tied to length.
- If Q stays below 10 % at all lengths at both sizes, length alone does not explain the difference and the sentence stands.
- **Change before any result, 02:50:** the weekly Kaggle GPU quota (30 h) was used up, so the notebook did not start. A smaller run goes
  ahead on CPU: 0.8B, 224 px, first 25 pairs. The rest (2B, 672 px, 100 pairs) is left for the H100.
- Theory gives no sign: a longer second input makes the first one's trace fainter, which both separates and weakens them.

## Changes to the draft, 1 Jan 2027 (separate ACL version, the internal submission is untouched)

- New: all 16 combinations at 0.8B and 2B (Section 6.4 and an appendix table), with shares, additivity and the exact match.
- New: plain accuracy understates how well order words are followed, because of a preference for *no*. The later change of reading rule is stated.
- Corrected: the abstract no longer says the marks are needed on paragraphs without qualification. 0.8B keeps 12 % there.
- Shortened to stay within eight pages: gate details (in the appendix already), and repeated sentences in Sections 6.2 to 6.4 and 7.

## Decisions

- Kaggle's weekly GPU quota is used up. No second account is used. The length test waits for the H100, with a small version on CPU.

- Granite is not used for a claim on SQuAD. OLMo-Hybrid 7B stays on the A6000 list, 200 pairs in float32.
- The missing 7 % of 2B on the reader question is not rerun: the row is not read under either rule.
