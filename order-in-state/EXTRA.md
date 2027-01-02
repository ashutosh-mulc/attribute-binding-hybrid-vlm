# Three further tests

Registered on 2 January 2027, before any run of `extra.py`. They answer three open points: whether removing a route costs more than its share for attention too, whether the results hold for longer inputs, and whether they depend on yes and no answers. Data: DOCCI photographs and SQuAD paragraphs only. Words: *first* and *last*. Signals are relative to the usual pass of the same pairs, with 95 % bootstrap intervals over pairs. A row counts only if it follows the words by the rule of the paper (both words right on at least 60 % of the pairs, mean signal above 0). Rows that do not follow are reported as such.

## T1. Removal (`removal`): attention against marks, same words

- **Runs.** Usual pass, exchanged attention, attention cut, exchanged marks, marks removed with the question's state kept, marks removed with it recomputed. The pairs, questions and seed of the paper, 200 pairs.
- **Measure.** Excess = signal left after removal minus the midpoint, (1 + signal after exchange) / 2. Below 0 means that removal costs more than half of what exchange costs.
- **Known before.** With eight words the shares imply an excess for attention of about 3 to 6 points on photographs at 0.8B to 4B, and about 25 to 35 at 9B and on the reader's question. This is an estimate from the sum rule, not a measurement.
- **Rule.** Excess counts in a row if its interval lies below 0. If attention shows it in more than half of the rows, the paper says that the extra cost is a general property of removing a route and draws nothing about marks from it. If attention shows it in no row, the paper may call it a property of marks. In between, both are reported and no general statement is made.

## T2. Length (`length`): paragraphs of 96, 384 and 1536 tokens

- **Items.** At 96 tokens an input is the start of a SQuAD paragraph, as in the paper. Longer inputs add the text of the same article that stands before it, so the phrase asked for always lies in the last 96 tokens. Both inputs of a pair have the same length and come from different articles, and each article is used once. 100 pairs, the same at every length. Question: does the first or last passage mention a phrase.
- **Runs.** Usual, each of the four routes exchanged, marks removed (question's state kept and recomputed), the state of an unrelated passage of the same length, attention cut.
- **Predictions.**
  - L1. The unrelated state restores the signal at every length (at least 0.75, interval above 0.65, at most 10 points fewer pairs right for both words).
  - L2. The marks carry the largest share of the reversal at every length.
  - L3. With longer inputs the first one fades more, so with the marks removed and the question's state kept the lean to the later input, relative to the usual signal of that length, is larger at 1536 than at 96 tokens (interval of the paired difference above 0).
- **Rule.** Each prediction is reported per model as met, not met (the opposite has its interval) or open. If L1 or L2 fails at a length, the paper limits that claim to shorter inputs. If L3 fails, the paper does not name fading as the source of the default on paragraphs.

## T3. Open question (`open`): no yes and no

- **Prompt.** `Describe the {first|last} image only, in one sentence.` The score is the log-probability of each of the two human sentences as the answer. The signal for a word is the mean over both orders of the score of the named image's sentence minus that of the other, over 2, so the general likelihood of a sentence cancels.
- **Runs.** Usual, marks exchanged, marks removed (kept and recomputed), state of an unrelated photograph, attention cut. 200 pairs. For the first 25 pairs the model also writes its own sentence (greedy, up to 30 tokens) in the usual pass, after removal and with the unrelated state. We count which human sentence shares more content words with it. Ties are reported.
- **Prediction.** After removal at most 25 % of the signal is left, *first* prefers the second image on more than half of the pairs, and the unrelated state restores the signal by the rule of L1.
- **Rule.** If this holds for a model that follows the words, the paper says that the finding does not depend on the yes or no format. If it fails, the paper says for which format it holds.

## Attention-only control, added on 2 January 2027 before any run

The paper has one attention-only model in full (Qwen3-VL 4B). We add Qwen3-VL 2B, and 8B if a larger GPU is free. Same scripts, same items. Runs: usual, attention exchanged, positions exchanged, attention cut, and for the three datasets of the paper all combinations of the two routes.

- **Prediction from Proposition 1.** Without a recurrent state only attention and positions are left. Exchanging both gives the reversed answer exactly, so their two shares and nothing else add up to the whole.
- **Known before, from Qwen3-VL 4B.** Attention carries 83 % on photographs and 58 to 60 % on paragraphs, positions the rest. With the inputs computed apart, which cuts attention and keeps the natural positions, order questions fall to chance (48 to 52 %).
- **Prediction for the new sizes.** Attention carries more than positions in every row that follows the words, and cutting attention leaves less than the share of the positions (excess below 0).
- **Rule.** If the excess for attention is below 0 in these models too, T1 is read as a general property of removal, whatever Qwen3.5 shows.

## Read from stored results after the text above was written and before any run of `extra.py`

The stored runs already hold T1 for some rows, with the words *first* and *last*.

| Model, data | Attention exchanged | Attention removed | Midpoint | Excess |
|---|---|---|---|---|
| Qwen3.5 0.8B, phrase | 0.91 | 0.83 | 0.95 | -0.13 [-0.14, -0.11] |
| Qwen3.5 2B, phrase | 0.86 | 0.79 | 0.93 | -0.14 [-0.15, -0.13] |
| Qwen3-VL 4B, photographs | -0.65 | -0.01 | 0.17 | -0.19 |
| Qwen3-VL 4B, phrase | -0.16 | 0.05 | 0.42 | -0.37 |
| Qwen3-VL 4B, reader's question | -0.20 | 0.05 | 0.40 | -0.35 |

For Qwen3-VL the value with attention removed is the run with the inputs computed apart, which cuts attention and keeps the positions. For the same two words and the marks, the excess on the phrase question is -0.13 (0.8B) and -0.15 (2B), so as large as for attention. By the rule for the attention-only model the extra cost is read as a general property of removal. The runs add the other rows and do not decide this any more.

## Other families, added on 2 January 2027 before the runs (`family.py`)

So far the paper rests on Qwen3.5, one other Gated DeltaNet hybrid (Olmo Hybrid) and one attention-only Qwen model. Two text models of other families are added.

- **Nemotron 3 Nano 4B** (NVIDIA): 21 Mamba-2 layers, 4 attention layers, no position embeddings. Another kind of recurrent layer.
- **Olmo 3 7B Instruct** (Ai2): the attention-only model that Olmo Hybrid was built to be compared with. Its authors replaced the sliding-window attention layers of Olmo 3 by Gated DeltaNet layers and kept the rest of the recipe close. Olmo 3 has rotary positions.
- **Olmo Hybrid 7B** is run again with the same conditions, since its attention was never removed.

**Items.** The phrase question and the reader's question on SQuAD, 200 pairs, *first* and *last*, the same items as in the paper, and the length test of T2 (96, 384, 1536 tokens, 100 pairs).
**Runs.** Hybrids: all combinations of marks, attention and question's state, marks removed (question's state kept and recomputed), state of an unrelated input (kept and recomputed), attention removed. Olmo 3: all combinations of attention and positions, attention removed with both settings of the positions, and everything closed, where Proposition 1 requires a signal of zero.
**Seen before this text.** Two random models of four layers to test the code (whole reversal -1.00, everything closed 0.00, blocks equal to one pass), and one pair of paragraphs on Nemotron, which followed both words.

**Predictions.**
- F1. In every hybrid that follows the words the marks carry the largest share, and the state of an unrelated input (question's state kept) restores the signal by the rule of T2, L1.
- F2. With marks removed and the question's state recomputed, both words lean to the later input (interval of the lean above 0).
- F3. In Olmo 3 attention carries more than positions, and with attention removed the signal is below its midpoint.
- F4. In every model removing attention costs more than its share (excess below 0).

**Rule.** A model is read only on rows where it follows the words. If F1 holds for Nemotron on at least one of the two questions, the paper speaks of hybrid models with Gated DeltaNet and Mamba-2 layers, otherwise of Gated DeltaNet hybrids, also in the title. F2 to F4 are reported per row as met, not met or open.

**Added on 2 January 2027, still before the runs: Gemma 4 E4B** (Google), attention only, with image input. It is the attention-only control on photographs from outside the Qwen family, so that this control no longer rests on Qwen3-VL alone. It has no recurrent state and says nothing about other hybrids. DOCCI, the phrase question and the reader's question, 200 pairs, with the conditions of Olmo 3. Photographs have 121 tokens here, so that the whole prompt lies within its attention window of 512 tokens, which Proposition 1 needs. The length test is skipped for the same reason. Predictions F3 and F4 hold for it as for Olmo 3. If E4B does not run in the number format of the GPU, E2B takes its place.
Seen before this text: three pairs each of photographs and paragraphs on E2B, to test the code. The reversed prompt was reproduced (-1.00 and -0.99) and everything closed left nothing (-0.01). E2B followed *first* but not *last* on the three pairs of photographs, so E4B may fail our rule there. That would be reported.
