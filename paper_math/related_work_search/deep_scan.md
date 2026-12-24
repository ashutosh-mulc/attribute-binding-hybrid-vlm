# Deep scan: who already has our findings, and what we can benchmark against

23 December 2026. For deciding what to pivot on. Not a Related Work draft.

## Bottom line

1. **"Isolate the recurrent state and image order stops mattering" is already out for text.**
   Rao and Callison-Burch (11 Dec) show it for multiple-choice options on Qwen3.5-based models,
   with bit-identical outputs at 4B and 27B. Our Theorem 1 and null test should not be the headline.
2. **Still open, as far as these searches reach:** the same question for two images, which of the
   two comes "first", and what isolation costs.
3. **Best benchmark:** SceneOne's protocol (1 Dec), rebuilt on images we may use (see B1). The
   paper reports a large two-image order asymmetry on Qwen3.5-4B and 9B, never looks at the
   inherited state, and our channels give a test of it.
4. **Overlap risk inside our own two papers.** The cost of isolation belongs to the merged
   empirical paper (CLAIMS.md), so the math paper cannot lead with it.

## Claim by claim

| Our finding | Closest prior work | Status | What is still ours |
|---|---|---|---|
| Closing all cross-input paths forces order invariance (Theorem 1, null test) | Rao and Callison-Burch (text, Qwen3.5); Cheng et al. (softmax only) | **Largely shown** | Images, the four channels stated as a set, a Lean proof for all weights |
| Swapping which image inherits the state mirrors the decision | Text state swaps exist (Mao and Feng) | Not found | The theorem and the donor test |
| Which part of the state carries the leak: recurrent matrices or convolution buffer | Rao: on Qwen3.5-4B, leaky recurrence alone changes 337 of 400 answers, leaky convolution alone 103 | **Shown for text** | Images look different: in our dev check (E021) both parts contribute. Owned by the merged paper, test tier still to report |
| The model leans to the first item | Rao: all three tested models favoured the option laid out first | Text analogue | The split into preference and reading of the word "first" |
| Without the inherited image state: no order sensitivity (F6), and at most 14% (0.8B) or 9% (4B) of the first-image contrast (F1) | None for images | Not found | All of it |
| The question reads the order signal from the second image's attention entries (K) | Liang and Jha, Afendulev et al. (text); Shin (one image) | **Pattern known**, order case not found | K carries an order signal between images that exists only because of the state |
| The same state causes harm and separates look-alikes | None. Rao argues for isolation, on a task where options are independent | Not found | All of it (owned by the merged paper) |
| A fitted head edit removes harm and keeps separation | Neighbours only: per-head decay scaling, state clamping, learned initial state, record deletion | Not found | All of it. Tested at 0.8B only |
| Machine-checked theory of information flow in a hybrid | Viswanathan et al. use Lean for attention expressivity | Not found | All of it |
| Interaction effects depend on the scale (Theorem 5) | Loftus 1978 | **Known** | Nothing. Cite it |
| Strict accuracy decomposes into H, A, B | Anudeep and Poddar | Known, already credited | Nothing |

"Not found" means not found in the searches listed at the end. It is not proof of absence.

## The closest paper: Rao and Callison-Burch

[Removing Position Bias in Decision Models](https://arxiv.org/abs/2612.17970)

- Options of a multiple-choice question are processed as branches of one prompt. An attention mask
  does not reach the recurrent state, so a later option inherits an earlier one.
- With the state isolated, shared positions and the mask, the answer no longer depends on option order.
- Qwen3.5-4B base: 361 of 400 answers change with option order under the mask alone, 6 when isolated.
  Accuracy at the original order is 62.5% isolated and 50.2% leaky.
- No images, and no machine-checked proof. Our all-channels-closed arm is their construction.

A difference worth noting: their leak is mostly the recurrence. Our dev check on images (E021, 20 to
30 items, not a paper number) finds that the recurrent matrices and the convolution buffer both
contribute, while for text passages it is mostly the matrices. So write "inherited state" for images,
not "recurrent state".

Note also the direction of accuracy: for their task isolation **helps**. For telling two look-alike
images apart, our results say it **hurts**. That contrast is the most useful thing to put next to
their paper.

## What to benchmark against

### B1. SceneOne: first-image omission (do this one)

[Kawakatsu, 1 Dec](https://arxiv.org/abs/2612.01895). Two images, "Are they exactly the same?",
asked in both orders. Content present only in Image 1 is reported much less often than content
present only in Image 2.

Their Table 1, asymmetry (b − c)/n, where 0 means order makes no difference:

| Model | Added segment | Pasted object | Removed object | Recolour |
|---|---|---|---|---|
| Qwen3.5-4B | 0.10 | 0.32 | 0.32 | 0.31 |
| Qwen3.5-9B | 0.83 | 0.52 | 0.31 | 0.29 |
| Qwen3.8-27B | 0.21 | 0.06 | 0.03 | 0.04 |

Their Table 2, removed objects detected out of 191 (source shown first / second):
4B 80 / 142, 9B 56 / 115.

**Our hypothesis, untested.** The second image is processed from the first image's state. Something
present only in Image 1 is then partly present in Image 2's representation, so the model answers
"Same". If so, processing Image 2 from a fresh state should shrink the asymmetry.

**What argues against it.** Transformer models show the asymmetry too (Gemma-4-31B 0.66 on
segments, InternVL3.5-38B 0.34). The state cannot be the whole cause. The experiment measures its share.

**Run.** Both orders, arms: usual, fresh state for Image 2, all four channels closed. Include their
identical-pair controls, since a fresh state may also make the model worse at comparing.

**Availability and licences (checked 23 December, not legal advice).** Their data is not released,
so there is no licence on it to check. The paper states what it intends:

| Part | Stated or found licence | Usable at a large company? |
|---|---|---|
| Their code and answer records | MIT | Yes, once released |
| Their drawn and edited items | "as the dataset card states", no card yet | Unknown |
| Photo pairs (pasted, removed, recolour) | each keeps its COCO photo's Flickr licence | **Not as a set** |
| Inpainting for removals (LaMa) | code Apache 2.0. Common weights trained on Places, whose data terms say non-commercial research only | Needs legal review |
| [OmniDiff](https://huggingface.co/datasets/IVC-liuyuan/OmniDiff) | card says CC BY 4.0. Some real pairs come from online videos, rights not documented | Needs legal review |
| SPD-Faith-Bench | card says Apache 2.0, but built from COCO 2017 photos | Same problem as COCO |

COCO val2017, counted from the official annotation file (5,000 photos):

- 69.5% are NonCommercial.
- 33.2% are NoDerivatives, so edited copies are not allowed.
- 17.2% are CC BY or "no known copyright restrictions" (862 photos). 25.6% with CC BY-SA added.
- 378 of the 862 have no person annotated, which also avoids most consent questions.

COCO's [terms](https://cocodataset.org/#termsofuse) say it does not own the photos and the user takes
responsibility. "Research only" does not settle it: Creative Commons says NonCommercial depends on the
use, not on who the user is, so research at a company is neither automatically allowed nor barred.
The paper mentions no filtering by licence.

**Use instead.** Reuse their protocol (both orders plus identical pairs), with a citation, on images
we control: our own drawn scenes, or pasted-object and recolour pairs built from the 378 photos
(no inpainting needed). Numbers then compare in pattern, not one for one. Their drawn-segment effect
is weak on 4B (0.10), so drawings alone may not show it at that size.

4B is a size we already run. 9B shows the largest effect and we have not run it.

### B2. Facet-Probe: how often reordering images flips the answer

[Paruchuri et al.](https://arxiv.org/abs/2606.26079), [code](https://github.com/yahskapar/facet-probe).
Multiple-choice questions with 2 to 5 images, reordered. Flip rates on MedFrameQA (195 items that
do not refer to image position), from the repository's result file:

| Qwen3.5 | 0.8B | 2B | 4B | 9B | 27B |
|---|---|---|---|---|---|
| Flip rate | 0.31 | 0.65 | 0.27 | 0.13 | 0.31 |

**Run.** Same items and orders, arms: usual, fresh state per image, all channels closed. This answers
"how much of a published flip rate comes from the inherited state", which they do not ask.

**Limits.** Their repository has no images, so MedFrameQA comes from Hugging Face. I have not
checked its licence or where its images come from. Our theorem is
stated for two images of the same shape, so this would extend it, not test it.

### B3. Shin: check our cache surgery against an independent one

[Shin](https://arxiv.org/abs/2612.08134), [code](https://github.com/skytinstone/twomemories).
Qwen3.5-0.8B, one image. Their Table 3, share of accuracy retained:

| Condition | DocVQA | ChartQA | TextVQA | POPE |
|---|---|---|---|---|
| Image's attention entries zeroed, state kept | 0.02 | 0.02 | 0.07 | 0.53 |
| Attention entries kept, state zeroed | 0.97 | 0.66 | 0.93 | 0.91 |

Reproducing these adds no novelty. It shows a reviewer that our interventions agree with someone else's.

### Comparison only, no run needed: where the question reads from

| Work | Input | From attention entries | From carried state |
|---|---|---|---|
| [Afendulev et al.](https://arxiv.org/abs/2609.04434), Qwen3.5-4B, retrieval | text | 0.89 | 0.00 |
| Same, language instruction | text | 0.01 | 0.70 |
| [Liang and Jha](https://arxiv.org/abs/2612.23920), Qwen3.5-9B, share following the edited prompt | text | 100% | 0% |
| Shin, DocVQA retained | one image | 0.97 | 0.02 |
| Ours, first-image contrast, 0.8B / 2B / 4B | two images | 1.13 / 1.20 / 0.83 | 0.05 / 0.04 / −0.02 |

The metrics differ, so the rows show a shared pattern and cannot be compared number for number.

## Suggested pivot for the math paper

1. **Demote order invariance** to a sanity check of the wiring model. Credit Rao and
   Callison-Burch as earlier for text.
2. **Lead with what is necessary on images:** without the inherited image state the words "first" and
   "last" have no effect, at both sizes, although attention and positions could in principle carry
   order. The first-image contrast then reaches the question through the second image's attention
   entries, which alone give back the contrast but only 38 to 80% of the sensitivity to the wording.
3. **Then the design question Rao leaves open:** when is there an edit cheaper than isolation? We have
   a criterion and a fitted edit. Say plainly that the edit is tested at 0.8B only, that it met its
   target in one of two wordings (rule P1), and that taking the second image's attention entries from
   a reset pass undoes the harm at 0.8B but not at 2B (rule L4).
4. **Add B1** as the external test. Most of our evidence is on scenes we generated.

**Settle first with the other sessions.** Point 2 sits close to a merged-paper claim: "first" and
"last" stop selecting an image without the state (E019). The two papers need to agree who states it.

With 12 days to 4 January, I would run B1 as a small first check (4B, pasted object and recolour on
permissively licensed photos, usual against fresh state) with the prediction written down beforehand, then B2 if it is cheap.
B3 only if a reviewer-proofing table is wanted. The project notes put the next Kaggle quota reset
on 26 December, so check the quota before planning around these runs.

## Search method and limits

- About 44 arXiv API queries and Semantic Scholar citation and reference lists for 14 seed papers
  (one call failed), giving 1,966 distinct candidates. About 27 web searches.
- Full text of 27 papers downloaded and searched for the relevant passages, abstracts of roughly 45
  read. Candidates were ranked automatically by title and abstract before reading,
  so a relevant paper with an unusual title could be missed.
- Not searched: OpenReview directly, Google Scholar.
- Most of the closest work is December 2026 preprints, not peer reviewed. Rerun the search before
  submission.
- Numbers were checked against the papers' HTML text or repositories. I ran none of their code.

AI assistance: the search, reading and this summary were done by an AI assistant (Claude).

## Other works named above

- Cheng, Zhang, Qiu. [Shared positions and permutation sensitivity](https://arxiv.org/abs/2611.28612)
- Mao, Feng. [Attention Spoils Recurrence](https://arxiv.org/abs/2612.21548)
- Anudeep, Poddar. [Where Compositionality Hides](https://arxiv.org/abs/2611.30538)
- Viswanathan et al. [Formally verified analysis of attention expressivity](https://arxiv.org/abs/2610.25341)
- Tan et al. [ViDM: order-robust parallel decisions](https://arxiv.org/abs/2611.32461)
- Repair neighbours: [decay scaling](https://arxiv.org/abs/2611.40077),
  [state steering](https://arxiv.org/abs/2612.32584), [S0 tuning](https://arxiv.org/abs/2604.01168),
  [Unwrite](https://arxiv.org/abs/2612.04321)
