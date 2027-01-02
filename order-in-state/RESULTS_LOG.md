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

## 1 Jan 2027, 04:00, H100 pods, `digest_h100.txt` (95 lines, all check codes intact)

All combinations (200 pairs, 179 for 9B on the reader's question). All rows follow the words (82 to 100 % of pairs). Check 0.000 everywhere.

| Model, data | S | A | P | Q | Departure |
|---|---|---|---|---|---|
| Qwen3.5 4B, DOCCI | 88+-1 | 5+-1 | 0+-1 | 7+-1 | 3 |
| Qwen3.5 9B, DOCCI | 70+-1 | 21+-1 | 0+-1 | 9+-1 | 2 |
| Qwen3.5 4B, SQuAD phrase / question | 62+-2 / 60+-2 | 10 / 9 | 6 / 4 | 23 / 27 | 2 / 4 |
| Qwen3.5 9B, SQuAD phrase / question | 54+-2 / 50+-2 | 10 / 9 | 5 / 5 | 31 / 35 | 2 / 4 |
| Olmo Hybrid 7B, SQuAD phrase / question | 58+-2 / 51+-2 | 2 / 2 | none | 40 / 47 | 0 / 0 |
| Qwen3-VL 4B, DOCCI / phrase / question | none | 83 / 58 / 60 | 17 / 42 / 40 | none | 0 |

- **Holds:** the marks have the largest share in all twelve hybrid rows that are read. A second hybrid, trained elsewhere, agrees.
- **Weaker than the draft said:** the draft quoted 94 and 91 % from the two smallest models only. The lead shrinks with size (94, 91, 88, 70 on photographs).
- **Close call:** Olmo Hybrid on the reader's question, 51+-2 against 47+-1.
- Marks removed, phrase question: 2+-2 (4B), 7+-1 (9B) left. Another past: 105 and 104.
- Computed apart, two photographs: 49, 48, 48, 47 % right. With one fixed borrowed state 75, 78, 96, 83 (together: 73, 85, 96, 96). Four and eight: one state 53 to 66,
  counted states 57 to 76. Written labels do not help (51 to 56). Runs that were repeated on another machine agree within 4 points.

## 1 Jan 2027, review point W1 tested on stored scores: the reviewer is right

After a reset, order is not gone. The words stop choosing and the model leans to the later input.

| Run | *first* | *last* | both words pick the later input |
|---|---|---|---|
| SQuAD 0.8B, reset (E021, 300 pairs, share of the usual mean) | -0.55 | +0.35 | 100 % of pairs |
| SQuAD 4B, reset (E021) | -0.91 | +0.84 | 100 % |
| CLEVR 4B, reset (E012, 300 pairs, an earlier frame) | -0.09 | +0.04 | 69 % (23 % earlier) |
| SQuAD phrase 0.8B, marks removed (158 pairs, eight words) | -1.57 | +1.84 | not computed |

- CLEVR 0.8B in E012 did not follow the words in the usual pass (2 % right for both), so its reset row (47 % later, 34 % earlier) is not read.
- On images the lean is much weaker than on text. The paper claims "both pick the later one" for paragraphs only.
- **New proposition (Default and choice).** If the order only changes how strongly each input is read, and by the same factor for every word, the two words get opposite signs
  or zero. Fading is such a case. A mark lets the word choose. Checked on 2,000 random memories: error below 1e-14, 946 of 946 cases with opposite signs. It was derived after the resets, and the paper says so.

## Changes to the draft, 1 Jan 2027, second round

- New: Section 5.4 with the proposition, Figure 4 (the two words apart), Figure 6 (shares, seven models), all intervals in Table 1, the phrase question, inputs computed apart on DOCCI.
- Corrected: "removes the order" (now: the use of order words), "one route at a time" for the CLEVR edits, "something came before" (now: an input of the same kind), the buffers at 0.8B and 2B,
  the words used in Table 16, the name of Theorem 7, the closest result of LinearKV.
- Moved to the appendix: Table 1 of the old version (SQuAD), the three-pasts figure, the write gate. Removed: the theory table, whose first row the review rightly rejected.

## Registered 1 Jan 2027, 04:12: where is the mark? (review point W3)

`locate`: the second input is read with or without the state left by the first. It leaves stored entries (attention cache) and what it wrote into the recurrent state. Each is taken from
the run with the mark or from the run without it (2 x 2). Written after the first two DOCCI pairs of a CPU pilot (0.8B: entries only 93, state only -1, neither -8), before anything else.
- The mark is **in the entries** if entries-only leaves at least 0.75 of the signal (interval above 0.65) and state-only at most 0.25 (interval below 0.35). These are the draft's limits for *restores* and *does not restore*.
- **In the state** if the other way round. **In both** otherwise, and then the paper says so.
- Read per model and dataset, only where the model follows the words. If the 4B or 9B rows disagree with 0.8B, all are reported.
- What it changes: Proposition 5 puts the mark into the stored entries. If the entries are not enough, that part of the theory does not describe these models.

## 1 Jan 2027, 04:16, length test, part that ran (CPU, 0.8B, DOCCI at 49 tokens, 25 pairs, float32)

S 92+-2, A 3+-1, P -1+-1, **Q 6+-1**, all -100, check 0.000. At 196 tokens it was Q 4+-1. Q stays below 10 % at 49 tokens, so at 0.8B shorter inputs do not explain the 21 % on
passages of 98 tokens. The 2B, 672 px and 100-pair parts of the registered test were not run, so the rule's second branch is met for this size and length only. They are dropped: the answer
would change one appendix sentence.

Pilot so far (CPU, 0.8B, float32, not enough pairs to read by the rule): DOCCI, 2 pairs: entries only 93, state only -1, neither -8. SQuAD phrase, 3 pairs: 88, 23, 29. The version for Olmo Hybrid and Granite
gives the ordinary pass exactly (error 0.000, one Granite pair). Decision: full run on the H100 (4B, 9B, 0.8B) and Olmo Hybrid. Nothing about it is in the draft yet. The draft names it as open in the Limitations.

## CORRECTION, 1 Jan 2027, 05:45: the E021 and E012 rows above were mislabelled

- The rows "SQuAD 0.8B / 4B, reset (E021)" are **not SQuAD**. E021's short format is one template sentence per passage ("There is {caption}."), built from scene captions. Draft commits 5294e39 to c4743ed showed
  them in Figure 4, the abstract and Section 6.1 as SQuAD paragraphs. That was wrong. The figure, the numbers and the data file are removed.
- This is also the answer to the second review's W1: +0.105 is the run on SQuAD paragraphs (E024), -0.10 was the run on one-sentence captions. They are different texts, not two runs of one test.
- The rows "CLEVR 4B / 0.8B (E012)" are twin scenes from the repository's own renderer, not CLEVR. They were never in the draft.
- Cause: the file was chosen by its question frame, which E024 shares, without reading the experiment's record.

## 1 Jan 2027, 05:50, Kaggle `ois-combos-fast`, rest (200 pairs, float32, complete) and the default on real paragraphs

SQuAD phrase question, eight words: marks removed leaves 12+-3 (0.8B) and **14+-2 (2B)**. Both miss the removal limit of 10. Another past 100+-4 and 104+-3. Attention cut 87+-3, 81+-2.

*First* and *last* apart, marks removed, both inputs still in the question's state (digest section E, share of the usual word use):

| | *first* | *last* | lean to the later | both pick the later |
|---|---|---|---|---|
| 0.8B, 200 pairs | -119+-12 | +150+-12 | +135+-11 | 96 % |
| 2B, 200 pairs | -35+-4 | +71+-5 | +53+-4 | 94 % |
| 0.8B, and no overwriting (158 pairs) | -108 | +140 | +124+-11 | 97 % |
| 0.8B, and no fading (158) | -56 | +72 | **+64+-8** | 83 % |
| 0.8B, and neither (158) | -39 | +51 | +45+-6 | 85 % |
| 0.8B, and neither, no attention (158) | -14 | +25 | +19+-5 | 64 % |

- **Holds on real text:** Proposition "Default and choice". **Fading accounts for about half of the default at 0.8B** (paired: 53 %), overwriting for about 9 %. The rest is not fading. This comparison was chosen after the resets were known.
- To do without a GPU: the same rows for 4B and 9B, DOCCI and the reader's question, from the pods' first `results/` (section E of the new digest).

## 1 Jan 2027, 06:15: code frozen, versions compared

- **Questions:** the oldest package with DOCCI and SQuAD (31 Dec, 01:25) and the current code build the same 8,000 pair questions and 5,200 list questions on each dataset (md5 of ids, texts and answers).
- **Computing code:** gdn, model, real and combos are byte-identical in every version since the 16 combinations were added. Since 31 Dec 01:25 the changes are a dtype option, the phrase question, a memory fix and a mask for Qwen3-VL only.
- **Scores:** 70 questions times conditions (SQuAD, 0.8B, 9 conditions, float32 on CPU) run with the oldest package and with the current code: largest difference 0.0.
- **Digest:** sections A to D are identical between the first and the current version on all 28 stored lines. Sections E and F are additions.
- **Found while checking:** the digest sent at 05:40 crashed on a folder with fewer than one complete pair (smoke folders). Fixed, and tested on finished, half-written, smoke, short, empty, missing and damaged folders.
- **Rule from now on:** no edit to a computing file until submission (`tests/test_frozen.py`). Every number in the paper from a digest is tied to its line by `paper/check_numbers.py`.

## 1 Jan 2027, 07:00: third and fourth review, and results that were already there

- Both ask for the mark itself, its place, three inputs and a second architecture. The earlier draft (29 Dec) already has these runs on drawn scenes and template passages. They are now Section 6.4 and Appendix H.
  Sources: `results/earlier_runs.md`. Photographs of those runs are left out (licence), and the paper says that the shared shift is weaker there.
- **Supports the claims:** one shared shift moves the choice and a random one does not. The first third of the layers sets the mark. Olmo Hybrid and Granite (Mamba-2) lose both words after a reset and regain them with an unrelated passage.
- **Limits, stated in the paper:** the shift restores *first* but not *last*, a real choice only for *image 1 / image 2* (75 %). The keys alone move the default but do not restore the choice. Olmo keeps 0.19 after a reset.
- On those short passages the question's state carries almost nothing (at most 0.04), on SQuAD 21 to 47 %. The shares depend on the material.
- Additivity per pair (0.8B, 2B, 16 combinations): median departure 1 % (photographs) and 3 % (paragraphs) of the mean signal, 95th percentile 3 and 8 %.
- Not changed: claims on fading (now backed by the switch-off test at 0.8B) and on content (an unrelated input, and the mean of 64, restore the words).
- Could not be read and is not cited: arXiv 2609.33093, suggested by a reviewer.
- To come without new runs: `results/report.md` of the pods (three inputs, single layers and content questions under every edit, on DOCCI and SQuAD up to 9B).

## 1 Jan 2027, about 06:25, H100 and A6000: sections E and F, and report.md of the first run

Files: `results/digest_h100_EF.txt` (15 lines, all check codes intact) and `results/report_excerpt.json` (copied from report.md, no check codes).

**The default, marks removed, both inputs in the question's state.** Rows that follow the words:

| | both words pick the later | lean (100 = usual word use) | left without overwriting | left without fading | neither | neither, no attention |
|---|---|---|---|---|---|---|
| DOCCI 0.8B, 2B, 4B, 9B | 97, 98, 98, 98 % | 50, 29, 11, 22 | .94 .97 1.0 .95 | **.38 .52 .64 .64** | .44 .55 .55 .59 | .10 .03 .09 .05 |
| SQuAD question 4B, 9B | 84, 88 % | 81, 34 | .86 .94 | **.64 .62** | .36 .38 | .25 .24 |
| SQuAD phrase 0.8B, 2B, 4B, 9B | 96, 94, 74, 71 % | 135, 53, 21, 10 | .92 (0.8B) | **.47** (0.8B) | .33 | .14 |

- **Holds in every row.** The fading test was chosen after the 0.8B phrase row and then read on six rows that had not been looked at. Fading accounts for 36 to 62 % of the lean, overwriting for at most 14 %.
- The draft's "about half" becomes "a third to two thirds". The default now also holds on photographs, where the lean is small (11 to 50).

**Where is the mark, Olmo Hybrid, SQuAD (registered 04:12).** Phrase: entries only 58+-3, state only 22+-2, neither 11+-3. Question: 43+-4, 30+-3, 8+-3. The rule for *in the entries* (at least 75 and at most 25) **fails**. By the rule
the mark is **in both**, more in the entries. Another past: 110+-5 and 99+-6. So on real paragraphs the marks are needed in a second hybrid (neither: 11 misses the limit of 10 by one point, 8 meets it), and their content is not.
Qwen3.5 (4B, 9B) has not been sent yet.

**Three inputs, 60 triples, first / second / third / last right (chance 50).** DOCCI 4B 98 97 97 97, marks removed 37 44 61 65. 9B 95 93 98 97, then 32 46 64 69. 2B 89 80 82 81, then 37 46 63 63. The default again favours later places.

**Content questions ("either input") with marks removed.** SQuAD 4B 81 to 83, 9B 87 to 86: unharmed. DOCCI 2B 73 to 71, **4B 91 to 68, 9B 96 to 77: content suffers too**, and comes back with another image's state (91, 96). So on photographs the edit is not selective at the larger sizes, and the paper says so.

**Labels and one state together, two paragraphs computed apart:** 4B 85 and 9B 86 (together with labels 86 and 88, labels alone 54 and 51, one state alone 60 and 63).

**Fading helps words for the last place and not those for the first** in all eight rows of the word table (difference 0.24 to 0.97 logits), as Proposition "Default and choice" says.

**Draft changes, 1 Jan, 06:30.** Figure 4 and Table 10 now cover all rows that follow the words. New Tables 11 (three inputs, content) and 12 (place of the mark in Olmo Hybrid). Weaker than before and stated in the paper: content also falls on photographs at 4B and 9B, and the mark is not only in the entries in Olmo Hybrid. Caught before sending: a caption said intervals of 4 points with no source, removed.

## 1 Jan 2027, 06:40, two open points before release

- Olmo Hybrid revision `ec62da5af0106ab4e83a60e07c4796ff358fd204`: confirmed by the author for the A6000 run.
- Section 6.1 and its table (E024, SQuAD reset): the numbers come from the internal draft, where `paper_internal_review/make_squad.py` generated the table. This repository still lists E024 as "registered, not run" and holds no result file.
  The same holds for the CLEVR tables (`make_clevr.py`) and the calibration table (`make_fit.py`). Their result files are to be found on the internal machine through the paths in these scripts.
- If E024 is lost it has to be run again with the registered items and rules, because the table would have no data behind it. It would add no new claim: the new SQuAD runs already cover the reset at four sizes.

## 1 Jan 2027, 06:55, final digest and report of all H100 and A6000 runs

Files: `results/digest_h100.txt` (now the final digest, 118 lines, all check codes intact, replaces the two earlier files) and `results/report.md` (final report). `results/parse_report.py` reads the report, so no number is copied by hand any more.
Against the earlier files only seven lines differ: six new rows of section F, and Qwen3.5 9B on the reader's question, now with all 200 pairs (S 51, was 50 with 179).

**Where is the mark (rule of 04:12).** Entries only / final state only / neither:

| | photographs | phrase | question |
|---|---|---|---|
| Qwen3.5 0.8B | 92 / 2 / -8, **entries** | 90 / 15 / 16, **entries** | not read |
| Qwen3.5 4B | 76 / 2 / 1, **entries** | 51 / 13 / 0, both | not run |
| Qwen3.5 9B | 51 / 3 / 0, both | 49 / 14 / 5, both | not run |
| Olmo Hybrid 7B | | 58 / 22 / 11, both | 43 / 30 / 8, both |

- The clean answer "it is in the stored entries" holds at 0.8B and on photographs at 4B only. At 9B the two parts alone add up to 54 on photographs, so they work together.
- The entries carry more than the state in all eight rows. 4B on photographs passes the rule narrowly (76 against 75).

**Labels and one state, phrase question:** two paragraphs computed apart reach 100 % at 4B and 9B, as when computed together. Labels alone: 53 and 51 %. Eight paragraphs with counted states: 66 and 89 % against 95 and 100 %.

**Photographs computed apart, second run (4B, 9B, float32):** within 3 points of the first run (bfloat16). The table keeps the first run, which has all four sizes. The numbers with labels at 4B and 9B come from the second.

No runs are open. Nothing further is planned.

## 1 Jan 2027, 07:05, raw scores of the earlier runs, checked

Files: `results/runs/E024` (SQuAD pairs, 300 items, 0.8B and 4B, run on 26 Dec on an A6000) and `results/runs/E073/*/e016_*` (CLEVR, 100 calibration and 300 test items, three sizes, H100). `paper/make_runs.py` now makes or checks the tables from them.

- **SQuAD table: every cell matches.** The registered rule (`scripts/e024_rules.py`) says: valid at both sizes, reset removes at 4B (carrier: recurrent, another paragraph restores), and misses the limit at 0.8B (0.105). This is what the paper says.
- **CLEVR: the rows usual, reset and another image match at all three sizes**, and so does the table for the first image alone.
- **Calibration table: the column "one image" did not match** (paper 96, 96, 97, raw 92, 96, 98). Its source is not in the archive. Replaced by the raw values. No claim rests on it.
- Still without files here: matrices, buffers, blank image, text line, delimiters, bare tokens, mean of 64 images, random state, exchanged states, wordings, inputs computed apart (all CLEVR, E073), and the appendix tables of E012, E025, E060 to E064 and the write gate.

## 1 Jan 2027, 07:30, new analysis of finished runs (no new runs). All of it was worked out after the data were known

Scripts: `results/compact.py` (shrinks the per-item files), `paper/make_law.py` (tables, figure and checks). Data: `combos_H.json`, `lists_right.json`.

1. **Sum rule.** Combination s on a prompt equals -s on the reversed prompt (proved, and true on all stored answers of 0.8B and 2B, largest gap 0.00012 logits). So constant, pairwise and fourth-order terms of the order signal are zero. Third-order terms: under 1 % of the signal in all six rows (up to 4 % for the lean of 2B, phrase).
   Joint exchanges from single ones, no fit, over pairs: R2 0.97 to 1.00 in the rows that follow the words. This uses the prediction that is odd in s. The plain one (ordinary pass minus single changes) gives 0.93 to 0.99.
2. **Two pulls.** The question's state pulls to the later input in 8 of 8 rows (0.03 to 0.62). The other routes pull to the earlier one in 8 of 8, at 9B only by 0.02, which is within the noise. Marks alone, 0.8B and 2B: -0.07 to -0.87.
   Pull of the question's state against the lean after removing marks: Spearman 0.93 over 8 rows (not independent, exploratory). Over pairs, phrase question: r = 0.43 (0.8B) and 0.53 (2B).
3. **Cap for one state.** Best possible with one state for all later inputs: 100, 75, 50, 50 % by place, mean 68.75 %. Measured on photographs: 53 to 66 %. Nothing exceeds it, also not on paragraphs.
4. **Another input's state.** All ten intervals within 0.90 to 1.10 after Bonferroni correction (margin chosen afterwards). Item by item it reproduces 95 to 99 % of the variation on CLEVR, 64 and 71 % on SQuAD paragraphs.

Moved to the appendix to make room: the toy figure, the theorem on what order leaves behind, the figure of the default.

## 1 Jan 2027, 15:40, per-item scores of 4B, 9B, Olmo Hybrid and Qwen3-VL (file per_item.tgz)

Sum rule and two pulls were found at 0.8B and 2B (07:30). This is the first look at single items of the other models.

1. **Symmetry: holds in all six models**, largest gap 0.00076 logits.
2. **Third-order terms: up to 4.2 % of the signal** (4B and 9B), 0.1 % in Olmo Hybrid. So "below 1 %" holds at 0.8B, 2B and in Olmo Hybrid only. For the lean up to 9 %. R2 of joint exchanges from single ones, over pairs: 0.97 to 1.00 at 0.8B and 2B, **0.70 to 0.95 at 4B and 9B**. Mean error at most 5 %.
3. **Two pulls: confirmed in all 12 rows that follow the words.** Marks to the earlier input (0.04 to 0.87), question's state to the later (0.04 to 0.60), no interval reaches zero. The doubt about 9B is settled (-0.05, -0.16, -0.04, all below zero).
   The question's state lowers *first* in only 5 of 12 rows, so it is no pure trace of fading. Earlier text claimed more.
4. **Cap for one state:** middle places at 47 and 49 %, as proved for the entries. **The last place is a little above 50 %** (54 [50, 58], 55 [52, 59]), so the question's state tells a little. The earlier sentence "so it does not" was wrong and is replaced.
5. Rank correlation between the pull of the question's state and the lean without marks: 0.88 over ten rows (was 0.93 over eight). Exploratory.

**Appendix on the write gate removed**, with its two tables, the Common Pile and AMI entries and the Base checkpoints: no result files can be found. It supported one side remark. Last version with it: commit 5ad7065.

## 1 Jan 2027, 15:56, CLEVR files checked, and a third review (Findings 3.0) worked in. No new runs

**Files (clevr_small.tgz).** `paper/make_clevr.py` makes the five CLEVR tables from the raw scores and checks Figure 3 and the tables on the mark.
- All 32 rows of the CLEVR tables and every number of Figure 3 match.
- **Passages, another passage's state:** 0.8B is 1.31, the paper said 1.30. 2B was marked "not run" but was run: 100 %, 1.43. Both corrected.
- **Layer groups (E012):** the paper said *first* stays right on 8 and 17 %. That was a stricter measure (all answers right) than the one the paper defines. Now given in H: first third reset 0.02 and 0.00, all others 0.88 and 0.71. Same reading.
- **Places in lists:** the table rounded 98.5 down while the text said 99. Fixed.
- Files of this archive that used other photographs were not copied into the branch and are not used.
- Not stored anywhere here: the columns "states exchanged" for the five hybrids and the sensitivities of the shared shift.

**New from finished runs.**
1. **Marks gate the other routes.** If marks only added a term, removing them would leave the midpoint of the usual pass and the pass with exchanged marks. Eight words: midpoint 0.14 to 0.41, left 0.07 at most. *First* and *last* with the question's state kept: midpoint 0.05 to 0.49, left 0.02 to 0.30, below it in 8 of 8 rows. So the share of the marks is a share of the reversal, and they are needed beyond it.
2. **Pairwise terms are not small before the two orders are compared:** 0.11 to 0.39 of the first-order terms in single margins. They cancel in the order signal, as proved.
3. **Olmo Hybrid, reader's question:** marks minus question's state 0.04 [0.01, 0.08]. Still the largest share, barely.
4. **Mean change of 64 drawn scenes on CLEVR (E023):** 80 and 99 % right for both words, 0.66 and 0.77 of the sensitivity (0.8B, 4B). Partial at 0.8B by our rule. Half of the CLEVR mean: 0.04 and 0.48.
5. Largest single third-order term: 2.3 % (choice), 7.2 % (lean, marks with attention and question's state, 4B).

**Review points that were right, and what changed.** Exchange and removal were mixed up (now separate, with proof and table). "Whatever the word" was wrong for the question's state (dropped). The shared shift in the entries only moves the default for *first* and *last* (now said, and the shared change of the state is the evidence for a shared mark). "Not a record of what it held" was too strong (kind and amount count). The first screen by plain accuracy is now in the main text, and its two rows carry a dagger. Claims are limited to Gated DeltaNet hybrids.
**Defended:** the loss of order is not a general failure (content on paragraphs unharmed), and the marks lead in all twelve rows.

## 1 Jan 2027, 16:48, fourth review (3.5), new analysis, control runs registered

**Confirmed from our data, and now in the paper**
- **The default grows without marks.** The lean to the later input lies above the midpoint in 8 of 10 rows, by a factor of 1.2 to 4.8, while the choice lies below it. *First* falls below its midpoint in all ten rows.
- **On photographs attention holds another 34 to 55 % of the lean**, on paragraphs 11 to 19 %.
- **Scale check (new):** on the scale of softmax scores the choice without marks stays below the midpoint for every ceiling in 6 of 10 rows. In the other four (0.8B and 2B photographs, 0.8B phrase, 4B reader's question) saturation could explain it.
- **Shares with eight words:** ten points lower on photographs, nine points HIGHER on the reader's question. The paper said lower for both. Wrong, corrected.
- **Dagger rows:** four numbers depend on them, not one. Corrected.
- **Layers, both words (E012):** at 4B a reset of the first third leaves 0.00 and -0.01 of H, of all others 0.71 and 0.77.
- **Labels** cost 12 points (2B) and 7 (4B) on two photographs computed together, same questions, and add 3 to 9 with eight.
- **Average past on template passages:** all items right for both words in four models, 1.01 to 1.30.

**Weakened.** The word gating is out of the abstract. Two pairs at 0.8B hint that the loss beyond the share may vanish when both inputs get a realistic past. CONTROL.md has the rules, written before the runs. On photographs at 4B and 9B the paper says that we cannot tell.

**Mathematics**
- Theorem on what order leaves behind is back in the main text (it had moved to the appendix for space).
- **Proposition 5 (ii) is stronger:** a softmax reader gets *last* right if and only if the marks add up to a gain for both inputs together. Contents drop out, and the mark may differ between inputs. No shared shift is needed. Suggested with the review, checked by hand, on 112,000 random readers and in Lean.
- **Theorem 4 has a shorter proof**, token by token. It holds for any order of the tokens.
- **Lean:** Propositions 1, 2 and 5 (ii), Theorems 3 and 4. Folder `lean`, builds without gaps.
- Cut: the theorem on distant pasts, the proposition on reserved keys, the proposition that one shared mark is enough.

**Waiting for runs:** control for A and B (Qwen3.5, Olmo Hybrid), Granite 4.0-H Micro, Tiny and Small for C. Code: `control.py`, `run_control.sh`. Checked against the earlier code: the same scores to three decimals on Qwen3.5 0.8B, and within 1e-7 on tiny Olmo and Granite models.

## 1 Jan 2027, evening, E075: the CLEVR experiments on DOCCI photographs (found on the Mac)

**What it is.** The scripts of the CLEVR runs (E016, E020 to E023, E067, E068) on 300 pairs of DOCCI photographs with human-written sentences, Qwen3.5 0.8B, 2B, 4B. Run on 31 December. Rules and thresholds unchanged. Data checked: DOCCI only. All nine verdicts recomputed from the raw scores, identical.

**Strengthens the paper (now in Sections 6.2, 6.3, 6.5 and Figure 3)**
- Reset: 0 % right for both words at all three sizes, sensitivity -0.04 to 0.00. Another image's state: 0.95 to 0.99.
- **Average change of 64 photographs: 1.01 and 0.98.** Average of 64 drawn scenes on photographs: 0.92 and 0.99. Noise: 0.00. A limitation is gone.
- **The reset image can still be read:** with the first image hidden, 91 to 95 % right against 81 to 91 % in the usual state (CLEVR and photographs, all sizes). At 4B on photographs its H still falls to 0.78.
- **One state, one place:** three photographs, one state for both later ones: 0 % right for second against third at every size. Counted states: 89, 84, 75 %.
- Exchanged states: words for the first place turn on all items, for the second 0 to 20 % stay right.

**New from our own earlier runs.** The loss on content questions at 4B and 9B on photographs is a shift toward "no". Computed apart, right answers fall from 95 to 73 % and 98 to 79 %, but a shown photograph still scores above an absent one in 98 and 99 % of comparisons (99 and 100 % before). Table "yes". Single scores exist for inputs computed apart only, not yet for removed marks.

**CLEVR sentences that did not carry over, changed in the paper**
- "The mark works near its natural size only": twice the average change is fine on photographs (1.03 and 0.94). Now said for CLEVR at 0.8B only.
- "Labels keep part of the order on at least 96 % of items at 4B": 79 and 58 % on photographs. Now 58 to 97 %.
- "A blank image gives back 0.41 to 0.46": 0.62 to 0.74 on photographs. Now 0.41 to 0.74.

**Not used, and said so in Appendix I.1:** the questions of E067 (do later words follow exchanged states less) and E068 (does the mark fade over several earlier images). Neither had a single outcome under its rule.

**Corrected on the way.** Two row names in the table on inputs computed apart were wrong. "First image removed" is a start from nothing, and "one state of the first image" is the state of one fixed image from outside. The numbers were right.

**Limits.** No 9B. 50 of the 600 test photographs are also in the other photograph runs, so this is a second test and not an independent sample.

**Control runs (A6000, H100):** still running. Before any result was seen, CONTROL.md now also asks for the share of comparisons for content. The accuracy rule stays the gate.

## 1 Jan 2027, 20:00, Lean removed

The Lean note and the folder `lean` are out of the paper and the branch (last version in commit 469010e). The proofs in the appendix stand by themselves. Also reworded: "No image, text or question in our test data comes from a generative model". The old sentence could be read as a statement about the text of the paper.

## 2 Jan 2027, 03:30, new Figures 1 and 2, single items

- **Figure 1** is now the finding, with one real DOCCI pair (test pair 345), the model's own answers and the rate over all 300 pairs. It replaces the sketch of the edits. **Figure 2** shows the four routes with the same photographs. Both are vector drawings. Nothing in them comes from an image generator.
- **New Appendix "Single Items"**: six pairs of photographs and five pairs of paragraphs, Qwen3.5-4B. The rule for choosing them is in `QUALITATIVE.md`, written before any item was seen, with one change after the counts and one skip, both noted there.
- **New finding, in Section 6.1 and the appendix.** After a reset the two kinds of input fail differently. Paragraphs: yes to both phrases on 557 of 597 prompts. Photographs: answers about the second one on 272 of 552, yes to both on 222, no to both on 30, still right on 28.
- **Against us, and said:** where the model says yes to both, the later input still has the higher score in 165 of 222 and 480 of 557 prompts, not in all. H compares scores, so it reports a clearer lean than the plain answers show.
- No other number or claim of the paper changed.

## 2 Jan 2027, 03:50, Figure 2 has its own photographs

Figure 2 now shows test pair 337 (fire truck, wooden house), Figure 1 keeps pair 345. The answer in Figure 2 is the one Qwen3.5-4B gives in its usual state. No number changed.

## 2 January 2027, morning: fifth review (3.5), what changed

- **Positions (W4).** Inputs computed apart keep the positions of the whole prompt, so the cap of 69 % is not strict. With positions alone the models are at chance (47 to 52 % on photographs, 49 to 50 % in Qwen3-VL 4B). Both facts are in the paper now.
- **Attention against its midpoint (W2).** From stored runs with the same two words: phrase question 0.8B 0.83 against 0.95, 2B 0.79 against 0.93, as large a gap as for the marks. Attention-only Qwen3-VL 4B -0.01, 0.05, 0.05 against 0.17, 0.42, 0.40. The extra cost of removal is a general property, and the paper says so. The saturation caveat (four of ten rows) is in the main text.
- **Marks on paragraphs (W1).** Main text, abstract and contributions now give what is left with the question's state kept: 0.02 to 0.03 on photographs, 0.13 to 0.30 on paragraphs, above our limit of 0.10.
- **Pairwise terms (W3).** Said to cancel by construction. The finding is the 4 %.
- **Counted states (W4).** They do not help on paragraphs (48 to 57 % against 52 to 59 % with one state). Reported.
- **Plain answers (W5).** New Table 1: after a reset 49 % about the other photograph, 40 % yes to both, on paragraphs 93 % yes to both.
- **Shared shift (W7).** Out of the main text. The appendix says that an earlier run on photographs was weaker and that nothing is claimed beyond drawn scenes.
- **Readability (W8).** One name for one measure: order signal (mean of H) and lean. The statement of the theorem on unknown contents moved to the appendix.
- **Also.** Wang et al. (ICLR 2025) cited, empty appendix heading gone, range of R2 explained, no explanation claimed for bare image tokens.
- **Registered, not run yet:** removal, length (96, 384, 1536 tokens), open question and the attention-only control (`EXTRA.md`). Kaggle: 2B and 4B (in the queue since 09:45). H100: `run_extra.sh` for 9B and Qwen3-VL 8B.

## 2 January 2027, 11:20: control runs of CONTROL.md arrived (H100 and A6000)

Stored in `results/control/`, checked by `paper/make_control.py`. 200 pairs, *first* and *last*, signal relative to the usual pass.

- **The registered gate does not hold.** If both inputs read the same past, the signal lies above the midpoint in all 14 rows that follow the words (by 0.02 to 0.47), not below it. The reading "marks open a gate for the other routes" is dropped. So is the sentence "removing marks costs more than their share" as a claim about marks.
- **What holds instead: an input needs a past, and whose past it is hardly matters.** Neither input has a past: 0.01 to 0.03 left on photographs, 0.09 to 0.37 on paragraphs. Both have the same average past: 0.21, 0.32, 0.57, 0.77 on photographs from 0.8B to 9B and 0.30 to 0.77 on paragraphs. At 4B and 9B every pair of photographs is then still right for both words.
- **The effects of the two pasts nearly add up.** The mean of the two settings is within 0.06 of the midpoint in 10 of 14 rows, 0.08 to 0.16 above in the others. Found after the runs, not predicted.
- **Average past** for the second input: restores by the rule in every Qwen3.5 row and on the phrase question in Olmo Hybrid and Granite. On the reader's question both keep the signal (1.18, 1.15) but lose pairs for *first* (64 and 75 % right for both), so partial.
- **Shared shift:** restores in Granite (0.86, 0.94), partial on paragraphs elsewhere, does not restore on photographs at 4B and 9B (0.14, 0.15), where it only moves the default to the first image.
- **Content:** kept on paragraphs (at most 4 points lost, 9 with one unrelated input in Olmo Hybrid on the reader's question). On photographs not kept at 0.8B (6 points) and 4B (15 to 17), kept at 9B (98 against 97 %), where a reset loses 17 points.
- **Granite 4.0-H Micro (Mamba-2)** follows both words on every pair. Exchanged marks -0.40 and -0.32, neither past 0.27 and 0.37, same past 0.43 and 0.48. The reset misses our limit of 0.10, as in Olmo Hybrid. All combinations of routes are missing for it: `run_family.sh granite` gives them. Granite Tiny came with 12 pairs only and is not used.
- **Missing for the registered comparison of content scores:** `control_content.jsonl` of 4B and 9B on photographs.


## 2 January 2027, 14:15: Qwen3.5 2B on Kaggle (`ois-extra-a`), read by EXTRA.md. Not in the paper yet

Still running: open question and paragraphs of 1536 tokens. Numbers below are from the printed log, the result files come when the run ends.

**T1, removal, 200 pairs.** Attention leaves less than its midpoint in every row: photographs -0.16 [-0.17, -0.15], phrase -0.14 [-0.15, -0.13], reader's question -0.17 (this row does not follow the words, 54 %). Marks, question's state kept: -0.07, -0.07, -0.13. So the extra cost is no property of marks. The paper already says so.

**T2, length, 100 pairs.**

| Tokens | usual, both right | exchanged marks | reset, question's state kept | reset, recomputed | unrelated state | attention removed | shares S, A, P, Q |
|---|---|---|---|---|---|---|---|
| 96 | 92 % | -0.31 (2 %) | 0.25 (26 %) | 0.14 (9 %) | 0.94 (100 %) | 0.78 (80 %) | 66, 8, 4, 23 |
| 384 | 94 % | 0.05 (26 %) | 0.40 (69 %) | 0.34 (39 %) | 1.11 (96 %) | 0.54 (71 %) | 47, 17, 13, 22 |

- L1 met at 96 and 384. L2 met at 96 and 384, with a smaller share at 384. L3 needs 1536.
- Not predicted: at 384 tokens a reset costs less. 39 % of the pairs are still right for both words, against 9 % at 96, and exchanged marks no longer reverse the answer. The statement that an input needs a past is weaker for longer paragraphs in this model. To be reported in the paper, after 1536 tokens and the 4B and 9B runs.

## 2 January 2027, 16:15: open question (T3), Qwen3.5 2B, 200 pairs of photographs. Not in the paper yet

Prompt: "Describe the first (last) image only, in one sentence." The score is the log-probability of the two human sentences, so there is no yes or no.

| Setting | signal | *first* right | *last* right | both right |
|---|---|---|---|---|
| Usual | 1.00 | 90 % | 92 % | 86 % |
| Marks exchanged | -0.68 [-0.70, -0.65] | 16 % | 14 % | 6 % |
| Reset, question's state kept | 0.11 [0.10, 0.13] | 36 % | 90 % | 25 % |
| Reset, recomputed | -0.00 [-0.01, 0.00] | 5 % | 96 % | 2 % |
| State of an unrelated photograph | 1.00 [0.99, 1.01] | 92 % | 90 % | 86 % |
| Attention removed | 0.85 [0.83, 0.87] | 88 % | 92 % | 86 % |

All three parts of the prediction are met at 2B: at most 25 % of the signal is left after a reset, *first* prefers the second image on more than half of the pairs (64 and 95 %), and the unrelated state restores the signal. By the rule the finding does not depend on the yes or no format for this model. 4B and 9B are still to come.
In its own sentences the model often describes the other image after a reset, and sometimes mixes both (a dog of one image with the water tower of the other). The count over all 100 sentences comes when the run ends.
Length 1536: 301 of 800 questions done, no errors.

## 2 January 2027, 20:35: the slow kernels

- **Mamba-2 (Granite, Nemotron): changed.** The plain code of transformers fills every input up to blocks of 256 tokens. Our inputs have 30 to 96, so most of the work was padding. `cached.py` and `family.py` now use blocks of 64, which is the same sum cut differently. Granite 4.0-H 1B on a CPU: 64 answers within 0.00004 logits. With blocks of 256 one pair was finished when the run was stopped after 280 seconds, loading included. With blocks of 64 two pairs took 176 seconds. GPU times are not measured yet.
- **DeltaNet (Qwen3.5, Olmo Hybrid): cause of the rounding on the A6000 found.** `flash-linear-attention` multiplies in the format tf32 on A6000 and H100, which keeps about three digits. A T4 has no tf32, so it agreed there and not on the A6000 (2e-03). Two settings should turn it off: `TRITON_F32_DEFAULT=ieee` and `FLA_TRIL_PRECISION=ieee`. Found by reading the code of version 0.6.2, not tested on an A6000 yet. Until then the plain version stays.
- **conv1d:** the package must be compiled. Its share of the time is being measured on a T4 (notebook `ois-fast-kernels`).

## 2 January 2027, 21:25: Qwen3.5 2B complete (T1, T2, T3). Files in `results/extra/`. Not in the paper yet

**T2, length, 100 pairs, the same at every length.**

| Tokens | usual signal | both right, usual | reset, question's state kept | reset, recomputed | unrelated state | shares S, A, P, Q | S, A, P, Q in logits |
|---|---|---|---|---|---|---|---|
| 96 | 0.85 | 92 % | 26 % | 9 % | 100 % | 66, 8, 4, 23 | 0.56, 0.06, 0.04, 0.19 |
| 384 | 0.54 | 94 % | 69 % | 39 % | 96 % | 47, 17, 13, 22 | 0.25, 0.09, 0.07, 0.12 |
| 1536 | 0.65 | 95 % | 84 % | 73 % | 93 % | 25, 13, 29, 29 | 0.16, 0.09, 0.19, 0.19 |

- **L1 met** at all three lengths.
- **L2 not met** at 1536 tokens. Positions carry 4 points more than the marks [0.7, 7.1], and so does the question's state [0.1, 7.4]. By the rule the paper limits "the marks carry the largest share" to shorter inputs.
- **L3 not met, the opposite holds.** The lean to the later input after a reset is smaller at 1536 than at 96 tokens, -0.19 [-0.28, -0.10]. By the rule the paper does not name fading as the source of the default on paragraphs.
- The marks' share falls by 40 points [37, 43] from 96 to 1536 tokens. The data do not show why.

**T3, own sentences, 50 per row.** Asked for the first image, the model describes the first one 44 times in the usual pass (1 second, 5 ties), 10 times after a reset (36 second, 4 ties) and 44 times with an unrelated state (2 second, 4 ties). Asked for the last one: 44, 32 and 42 describe the second image.
