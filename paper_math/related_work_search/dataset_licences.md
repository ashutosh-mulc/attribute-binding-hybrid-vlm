# Licences of the datasets our experiments use

23 December 2026. Question: can a large tech company use them, at least for research?
This is a reading of licence texts and official pages, not legal advice.

## Verdicts

| Data | Reported in | Licence of the images or text | Verdict |
|---|---|---|---|
| NaturalBench, DOCCI photos | math paper, merged paper | [CC BY 4.0](https://google.github.io/docci/), by Google | **Usable**, with credit |
| NaturalBench, Flickr30K photos | same | [non-commercial research and/or education only](https://shannon.cs.illinois.edu/DenotationGraph/) | **Not cleared** |
| ColorSwap | merged paper | [MIT](https://huggingface.co/datasets/stanfordnlp/colorswap), all images generated | **Not approved for use** (user, 24 Dec). Do not use |
| SQuAD (text passages, E021) | internal test | [CC BY-SA 4.0](https://huggingface.co/datasets/rajpurkar/squad) | **Usable**, credit and share-alike |
| SugarCrepe, and maps fitted on COCO | merged paper, encoder sections | [COCO](https://cocodataset.org/#termsofuse) Flickr licences | **Not safe as a set** |

## NaturalBench

- The [dataset card](https://huggingface.co/datasets/BaiqiL/NaturalBench) says Apache 2.0, and lists
  Flickr30K, DOCCI and XM3600 as image sources. The card's licence cannot widen the terms of the photos.
- [Flickr30K's terms](https://bryanplummer.com/Flickr30kEntities/): the images are "solely provided for researchers and educators who wish to use the
  dataset for non-commercial research and/or educational purposes". Its authors do not own the photos.
- Our yes/no items come only from Flickr30K and DOCCI: 650 and 800 of 1,450.

| Set of items we use | All | DOCCI |
|---|---|---|
| E016 dev | 100 | 59 |
| E016 test | 500 | 263 |
| Fresh set E020 | 300 | 171 |
| Fresh set E021 | 300 | 171 |
| Set E022 | 250 | 136 |

- Check on the labels: 67 DOCCI pairs contain an image of about 480x360. I looked at four such pairs. They look
  like the same photo series at a smaller size, so I kept the labels.

## Do the results survive without the Flickr30K photos?

Recomputed from stored per-item scores with `docci_only.py` in this folder. No GPU run. **Post hoc,
not pre-registered.**

E016, share of items where the model tells the two photos apart when asked about the first:

| Model | Items | Usual | After reset | Cost [95% CI] |
|---|---|---|---|---|
| 0.8B | all, 500 | 0.910 | 0.174 | 0.736 [0.686, 0.784] |
| 0.8B | DOCCI, 263 | 0.951 | 0.179 | 0.772 [0.707, 0.829] |
| 4B | all, 500 | 0.986 | 0.082 | 0.904 [0.874, 0.932] |
| 4B | DOCCI, 263 | 0.992 | 0.091 | 0.901 [0.863, 0.935] |

"Another photo's state keeps it" and "no cost from an unrelated earlier photo" also hold on DOCCI.

Math paper, photo test (S-natural), share of the first-image contrast that each part gives back:

| Model | Items | Attention entries | States alone |
|---|---|---|---|
| 0.8B | all, 200 | 0.83 | 0.21 |
| 0.8B | DOCCI, 104 | 0.83 | 0.20 |
| 4B | all, 200 | 0.54 | 0.05 |
| 4B | DOCCI, 104 | 0.53 | 0.04 |

Not rechecked: the other runs that use these photos (E019 to E023).

## ColorSwap

**24 Dec: not approved for use (user), so do not use it whatever the licences below allow.** The notes are kept as a record.

Card and [code repository](https://github.com/Top34051/colorswap) say MIT. Access is gated with
automatic approval. No third-party photographs: all 2,000 images are generated. Generators as stated
in the [paper](https://arxiv.org/abs/2402.04492), section 2 and appendix A:

| Generator | Images (of 2,000) | Terms | May outputs be used commercially? | Condition to note |
|---|---|---|---|---|
| SDXL Base 1.0, run locally | 994 | [CreativeML Open RAIL++-M](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md) | Yes. The licensor claims no rights in outputs | Banned uses in Attachment A. No clause on training other models |
| DALL-E 3, paid API | 967 | [OpenAI Business Terms, Nov 2023](https://openai.com/policies/nov-2023-business-terms/) | Yes. Output is assigned to the customer | Customer may not use output to build AI models that compete with OpenAI (classifiers and embeddings kept in-house are excepted) |
| Midjourney, via Discord | 39 | [Terms dated 10 Feb 2023](https://bosukete.com/wp-content/uploads/2023/03/Midjourney-Terms-of-Service.pdf) (unofficial copy) | Depends on the plan | Paid users own their images. Free users get CC BY-NC 4.0. **The paper does not state the plan** |

Captions: 691 items written by people or rules, 203 by GPT-4, 106 by Claude 2.
[OpenAI](https://openai.com/policies/nov-2023-business-terms/) and
[Anthropic](https://www.anthropic.com/legal/commercial-terms) both give outputs to the user and bar
using them to train competing models. The Anthropic text read is the current one (June 2025), not the
one in force when the captions were made, and the paper does not say how either model was accessed.

Reading:

- Evaluating a model on ColorSwap is not restricted by any of these terms.
- The competing-model clauses bind whoever agreed to the terms, here the dataset's authors. If anyone
  plans to **train** on ColorSwap, ask legal first.
- SDXL's licence also says no use of an output may contravene the licence. Whether that reaches later
  users of the images is a legal question. Our use is not on the banned list.
- Drop the Midjourney images. In our test split that is 3 of 300 items. Without them E014 is unchanged
  (strict cost of the reset 0.803 to 0.805 at 0.8B, 0.947 to 0.946 at 4B; `colorswap_no_mj.py`, post hoc).
- The paper notes the generators were trained on sources that are not transparent.

## SugarCrepe and COCO

SugarCrepe uses [COCO val2017 images](https://github.com/RAIVNLab/sugar-crepe). Of those 5,000
photos, 69.5% are NonCommercial (counted from the official annotation file). Results on it, and maps
fitted on COCO images, have the same problem as SceneOne's photo pairs.

## Not covered

Model licences, MedFrameQA, and the Visual Genome images that `code/embed_real.py` also loads.
