# E013: Do the DeltaNet-state results carry over to ColorSwap images and captions? (gate G13)

_Pre-registered 2026-12-21, before any model output on ColorSwap. Do not edit the sections above "Results" after a run
exists._

## Question
All results so far use rendered two-shape scenes and one caption template. ColorSwap (stanfordnlp/colorswap, revision
3e1420f4997c46b871f0436635750f9fc6623459, MIT licence, gated) gives 1,000 items of two generated images and two
captions that differ only in which object has which colour. Before a test-split run: (i) can Qwen3.5-0.8B bind these
single images at all, and (ii) does rewinding the inherited DeltaNet state cost the first-image answer here too?

## Setup (code/qwen/g13.py; its docstring is the exact definition)
- Images resized to 448x448 (196 visual tokens each). Captions as distributed. Prompts, interventions and the quadruple
  as E012 (g12.py): state replaced at the second image's start, attention cache untouched.
- Arms: **alone** (one image); **recall** (question about the first image P, Q = P's twin): usual, rw, sw_other;
  **pair** (question about the last image, twin first): usual, usual_R6, rw, rw_R6, sw_other, sw_other_R6;
  **harm** (question about the last image, first image = image_1 of the next item): usual, rw.
- Items: the official **train** split is the development set; the gate uses the first 60 of a fixed permutation
  (numpy RandomState(13)). The official test split (300) is not loaded in this tier.
- Qwen3.5-0.8B float32, Apple GPU of one Mac. Validity: identities of E012 on the first item (<= 1e-4; plain forward
  <= 1e-3), every score finite.

## Gate tier (G13; scripts/e013_gate.py; strict = H > max(|A|, |B|), pairing = H > 0; 95% paired bootstrap)

| Check | Pass |
|---|---|
| valid | as above |
| c1 the model binds single ColorSwap images | alone: pairing >= 0.70 and strict >= 0.35 |
| c2 the first image is answerable with its twin second | recall usual: strict >= 0.30 |
| c3 the rewind costs it | recall usual - rw: strict >= 0.20 with CI lower bound >= 0.08 |

**G13 passes iff valid, c1, c2 and c3.** Unlocks: a pre-registered run on the 300 test items at both sizes.
On fail of c1 or c2: the model's binding on these images is too weak for the twin contrasts to mean much; record it
(a result: the synthetic findings are not testable there at this size) and ask the human whether to try 4B on dev.
On fail of c3 with c1, c2 passing: the rewind result does not carry over to ColorSwap at 0.8B; record it as a negative
result and report it in the paper.
Logged, not gating: sw_other on recall, every pair and harm variant, H, answer accuracy, yes-rate, AUC.

The thresholds are first proposals, set without any ColorSwap output (chance: pairing 0.5; strict below 0.2).

## Cost
About 60 items on the Mac GPU; no Kaggle quota.

## Disclosure
The variants and hypotheses come from the synthetic results (E007, E009, E011). Nothing was scored on ColorSwap before
this was written. Three train rows were printed to read the format (ids 0-2: captions, image sizes, sources); no images
were viewed. Images in the set are diffusion-generated (Stable Diffusion XL, Midjourney, DALL-E 3), not photographs.
