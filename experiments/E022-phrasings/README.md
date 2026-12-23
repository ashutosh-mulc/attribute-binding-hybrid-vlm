# E022: Do other wordings of "first" and "last" also need the inherited state? (gate G22)

_Pre-registered 2026-12-23, before any execution of `code/qwen/g22.py`. Do not edit the sections above "Results" after a
run exists._

_Amended 2026-12-23 12:30, before any run: two labelled phrasings (`picture_label`, `first_last_labelled`) and their
claim rule added._

## Question
Every earlier run named an image with the words "first" and "last". Resetting the DeltaNet states at the second image's
block start stops those two words from selecting an image (E019, E021). The effect could be a quirk of the two words. Do
other ways of naming an image by its order depend on the inherited state too?

## Setup (code/qwen/g22.py)
Prompt [chat prefix][image block P][image block Q][question], as E021. Two conditions: `usual`, and `rw` (the recurrent
matrices and the convolution buffer of every DeltaNet layer are set, at Q's block start, to the state after the chat
prefix). The attention cache is never touched. Score s = logit(Yes) - logit(No), one forward per question.

Eight phrasings, each with a question that names P and one that names Q:

| Name | Twins (rendered scenes, `c` = a caption) | NaturalBench (`c` = the item's question) |
|---|---|---|
| `first_last` (all earlier runs) | Does the first / last image show "c"? | Answer about the first / last image only. c |
| `first_second` | ... first / second image ... | ... first / second image ... |
| `earlier_later` | ... earlier / later image ... | ... earlier / later image ... |
| `numbers` | Does image 1 / image 2 show "c"? | Answer about image 1 / image 2 only. c |
| `word_after` | Is "c" shown in the first / last image? | c Answer about the first / last image only. |
| `chinese` | 第一张 / 最后一张图片里是否显示了“c”？ | 请只根据第一张 / 最后一张图片回答。c |
| `picture_label` (labelled) | Does Picture 1 / Picture 2 show "c"? | Answer about Picture 1 / Picture 2 only. c |
| `first_last_labelled` (labelled) | as `first_last` | as `first_last` |

English questions end with "Please answer yes or no.", the Chinese ones ask for "Yes" or "No" so that the score is the
same. Exact strings are in the script and are copied into every output file. No labels are added to the prompt, except for
the two labelled phrasings, where the chat template writes "Picture 1: " and "Picture 2: " before the images. There the
states are set at the start of the second label, so that the label and the image are both read from the edited state.
An earlier development run (E010) found that labels did not remove the cost of the reset on the answer about the first
image.

## Data
- Gate (dev): twin scenes 2100-2129 and NaturalBench yes/no dev items 60-89, at 4B.
- Test: twin scenes 4900-5199 (never used), 4B. NaturalBench `order[1200:1450]` of the E016 permutation (250 items, never
  scored by any experiment), 4B float16 and 0.8B float32. These 250 items are also E023's test items.

## Measures and criteria (E019's, as E021)
Quadruple rows = the image asked about, columns = the item's two captions or questions, both orders of the two images.
Per item, **both** = H > 0 in the arm that names P and in the arm that names Q; **sensitivity** = the mean of the two H;
**ratio** = mean sensitivity in a condition / mean sensitivity in `usual`, paired bootstrap (5,000 resamples, seed 2027).
- **removes**: both <= 0.10 and abs(ratio) <= 0.10 with CI inside [-0.15, 0.15].
- **keeps**: ratio >= 0.75 with CI lower >= 0.65, and both >= usual both - 0.10.
- else **partial**. A reset that only made the answers random would give both near 0.25 and count as partial, so both and
  ratio are always reported with the label.

## Gate G22 (dev)
| Check | Pass |
|---|---|
| valid | identities within DECISIONS.md D17 (I22_noop same route, I22_plain different route), every score finite |
| c1 the model follows the words | `first_last`: usual both >= 0.60 and sensitivity CI lower > 0 |

Judged per job. The other phrasings are logged, not decided. On fail of valid: fix the harness and rerun at a new
revision, recorded below. On fail of c1 for a job: that job is dropped from the test tier.

## Test tier rules (each job, each phrasing) — fixed now
| Rule | Verdict |
|---|---|
| T0 the model follows the wording | usual both >= 0.60 and sensitivity CI lower > 0. If not, that wording is reported as not followed and nothing else is read for it |
| R0 (only if T0) | the reset **removes** / **keeps** it, or **partial** |

**Claim rules.** "The dependence on the inherited state is not tied to the words first and last" is written only if, in
every test job, every followed unlabelled phrasing other than `first_last` is **removes**, and at least one such phrasing
is followed. Otherwise the paper says which wordings kept working after the reset and narrows the claim to the others.
"Labels written before the images do not make up for the inherited state" is written only if, in every test job, every
followed labelled phrasing is **removes** and at least one is followed. "Labels make up for it" is written only if every
followed labelled phrasing is **keeps**. Otherwise each is reported as it is.

## Predictions
The reset removes it for every phrasing the model follows. Least confident for `numbers`, `chinese` and
`picture_label`.

## Cost
E021's gate took 13 to 14 s per item at 4B for 11 conditions. Gate: about 20 minutes. Test: about 3 hours.

## Data handling
NaturalBench (Apache-2.0, images from Flickr30K and DOCCI) goes to Kaggle as a private dataset with a licence notice and
is deleted after the runs.

## Results
_(none yet)_
