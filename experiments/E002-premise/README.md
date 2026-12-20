# E002: Premise — binding present in the visual tokens but not fully read (gate G1)

_Pre-registered 2026-12-20, before any G1 run. Do not edit the sections above "Results" after a run exists._

## Question
In Qwen3.5-0.8B, is "which shape has which colour" linearly decodable from the decoder's hidden states over the
image tokens, and does the text side fail to use all of it in at least one regime?

## Hypothesis
Binding is decodable from the object cells at some depth (>= 0.90 on held-out shape pairs, where a bag-of-words
representation scores at most 0.50), and the read is incomplete in at least one regime: the strict decision fails
often (strict <= 0.80), or the caption/image preference outweighs the interaction (mean H <= mean max(|A|,|B|)),
or the readout position decodes clearly less than the object cells.

## Setup
- Model `Qwen/Qwen3.5-0.8B`, fp32, transformers 5.27.1, Kaggle T4; harness and scoring as in E001 (template T1).
- Scenes: dev seeds 2000-2149 (150 quadruples), prenominal captions.
- Regimes (quadruple scores, H/A/B as in metrics.py):
  - `base`: 256-px canvas, 64 visual tokens;
  - `canvas1024`: the same 256-px scene centred in a 1024-px canvas (1024 tokens; an arm-E level);
  - `distractor`: 256 px plus a third object in a free slot, with object 0's colour from image A and a shape not
    in the caption, identical in both twins.
- Probes on decoder hidden states at 25 depths (decoder input = vision-encoder output, and after each of the 24
  layers). Example = (image, named shape); label = that shape's colour. Per-shape multinomial logistic regression
  (StandardScaler, C = 1.0, max_iter 5000; fixed, not tuned). Train on scenes whose shape pair is not held out; test
  on scenes in the 4 held-out pairs (square-circle, triangle-cross, diamond-star, square-cross; about 31 scenes,
  124 examples). Both twins of a scene are always in the same split, so a representation that encodes only which
  colours and shapes are present scores at most 0.50 (checked with a one-hot bag-of-words control).
  - `obj`: equal-weight mean of the two objects' cell means (cells with >= 5% object pixels) -> **c1**. A code that
    is additive in colour and shape within each cell gives both twins the same vector, so only conjunctive
    features can pass. (Amended before the run, after the local code test: the area-weighted union mean lets a
    linear probe read "the larger object's colour" from object size, e.g. squares cover more cells than stars.)
  - `union`: mean over the union of both objects' cells, area-weighted (logged, for comparison)
  - `img`: mean over all 64 image tokens (logged; lesson L4: object information spreads)
  - `named`: mean over the named shape's own cells (logged; local colour, expected near ceiling)
  - `read`: hidden state at the last input token of `What color is the <shape>? Answer with one word.` -> c3
- Colour QA (logged): answer logits of the 6 colour words (logsumexp over the first tokens of "Red"/"red" etc.);
  accuracy among the 2 colours present (bag-of-words ceiling 0.50) and among all 6, over 150 scenes.
- Lesson L2, path sensitivity (logged): 20 dev scenes with a blank 1792-px image before the target (template T2):
  max |delta s|, max |delta H| and number of strict decisions changed between per-image and joint encoding, plus
  the repeat floor of the per-image route. Only differences are reported; arm-D H values are not inspected before G2.
- Lesson L1 (logged): image-token states must not depend on the question that follows them (causal decoder); the
  max difference between the two questions about the same image is recorded.
- Code: code/qwen/g1.py; config: config.gate.yaml.

## Gate tier (G1)
| Check | Pass |
|---|---|
| c1 present | max over the 25 depths of the `obj` probe's held-out accuracy >= 0.90 |
| c2 recognition | colour-replacement choice (T1, base) >= 0.90 over 300 decisions |
| c3 not fully read | in >= 1 regime: strict <= 0.80, or mean H <= mean max(\|A\|,\|B\|); or max-depth `read` probe <= max-depth `obj` probe - 0.10 |

Point estimates decide. 95% paired-bootstrap CIs over scenes (5,000 resamples, seed 2027) are reported with them.
Max-over-depth accuracies are optimistic (selection over 25 depths on ~124 test examples); the paper will use
full depth curves from the main tier, never these maxima.

On fail: c1 -> (human): binding is not linearly present; consider a nonlinear probe or pivot. c2 -> prompt format,
then (human). c3 fails in every regime -> (human): pivot to "why it succeeds" (C-only paper).
Unlocks: G3, G2.

Cost: about 0.5 GPU h (E001: 0.09 s per base forward; 1024-px canvas and arm-D forwards 0.5-3 s).

## Results
Run: Kaggle script kernel `ab-e002-g1-premise` v1, Tesla T4, torch 2.11.0+cu130, transformers 5.27.1, no fla kernels.
Commit 268cb7d. 785 s of measurement, 27 min wall. Summary: results/qwen/E002/out/g1_summary.json (features in
g1_features.npz, kept out of git).

| Check | Result | Pass |
|---|---|---|
| c1 present | `obj` probe max 0.48 over the 25 depths (layer 19); bag-of-words control 0.50 | **no** |
| c2 recognition | colour-replacement choice 0.997 [0.99, 1.00] (300 decisions) | yes |
| c3 not fully read | no regime qualifies (below) | **no** |

Probe accuracy on the 4 held-out shape pairs (31 scenes, 124 examples), at the decoder input and after layers
0-23 (best depth in brackets):

| Pool | Max | Reading |
|---|---|---|
| `obj` (equal-weight object cells) | 0.48 (19) | at the bag-of-words ceiling at every depth (0.34-0.48) |
| `union` (area-weighted cells) | 0.48 (4) | same |
| `img` (all 64 tokens) | 0.56 (15) | barely above the ceiling |
| `named` (the shape's own cells) | 0.83 (decoder input), falls to 0.65-0.69 by the last layers | local colour is there |
| `read` (answer position of "What color is the <shape>?") | 1.00 (from layer 15 on) | the model has bound the answer |

Colour QA: 0.975 [0.96, 0.99] among the two colours present (0.98 on held-out-pair scenes), 0.975 among all six.

| Regime | Pairing | Choice | Strict [95% CI] | Mean H | Mean max(\|A\|,\|B\|) |
|---|---|---|---|---|---|
| base (256 px) | 0.99 | 0.95 | 0.90 [0.85, 0.95] | 8.16 | 1.20 |
| canvas1024 | 1.00 | 0.99 | 0.99 [0.98, 1.00] | 8.84 | 0.80 |
| distractor | 0.98 | 0.89 | 0.86 [0.80, 0.91] | 6.31 | 1.34 |

Lesson checks: image-token states are identical for the two questions about the same image (max delta 0.0, L1).
Encoding path (L2, 20 scenes, blank 1792-px image before the target): joint vs per-image encoding moves s by at most
7.2e-4 and H by at most 3.2e-4 (relative 1.5e-4, mean H about 8); no strict decision changes; repeat floor 0.0. The
G0b c6 drift is therefore about four orders of magnitude below the effects we measure.

## Gate decision
2026-12-20: **G1 failed** on c1 and c3 (c2 passed). Recorded in the ledger; this is a result, not a rerun case.
What it shows (dev, gate tier): binding is *not* linearly decodable from the visual tokens, pooled over the objects
or the whole image, at any depth (at the bag-of-words ceiling), while each object's own cells carry its colour; yet
the model reads binding almost perfectly (QA 0.975; answer-position probe 1.00; strict 0.86-0.99, and growing the
canvas to 1024 px does not hurt). Pre-registered on-fail: (human) pivot. Decision pending with the user. G3 (run
under a human override before this decision) localizes the read to the softmax-attention layers.

## Erratum and re-analysis (2026-12-20, after the decision; exploratory)
**c1 could not detect the form of binding the model uses.** It probed features averaged over the two objects (equal
weight) or over the whole image. If each object's tokens carry its own colour and shape (binding by co-location),
swapping the colours between the same two shapes leaves that average unchanged, so the two twins have *identical*
pooled vectors and no probe of any kind on them, linear, bilinear or nonlinear, can beat the bag-of-words ceiling of
0.50. c1 therefore tested only for a conjunctive code (a feature for "red AND square" that survives pooling) and
found none. It did not test whether binding is in the image tokens. The G1 decision (failed) stands as recorded;
the reading "binding is not in the visual tokens" in the Gate decision above is withdrawn.

An information bound makes the same point: the caption can learn about the image only from the image tokens, and
colour QA was 0.975 on a balanced two-way choice, so those tokens carry at least 1 - h(0.025), about 0.83 bit, of
which-colour-goes-with-which-shape.

Re-analysis of the saved features (code/qwen/g1_reanalysis.py; results/qwen/E002/out/g1_named_reanalysis.json): one
colour probe for all shapes (standardise, PCA, logistic regression; settings chosen by grouped 5-fold CV on training
scenes only), read from the named object's own cells (E002's oracle token mask), trained on 11 shape pairs and tested
on the 4 held-out pairs (31 scenes; 95% bootstrap CI over scenes). Applied to the *other* object's cells, the same
probe should return the other colour if binding is by co-location, i.e. score near 0.

| Decoder depth | Own cells [95% CI] | Other object's cells |
|---|---|---|
| input | 0.935 [0.895, 0.968] | 0.024 |
| after layer 3 | 0.927 [0.887, 0.968] | 0.024 |
| after layer 7 | 0.887 [0.823, 0.944] | 0.016 |
| after layer 11 | 0.895 [0.839, 0.944] | 0.016 |
| after layer 15 | 0.815 [0.742, 0.887] | 0.040 |
| after layer 19 | 0.774 [0.685, 0.855] | 0.056 |
| after layer 23 | 0.645 [0.540, 0.750] | 0.081 |

Reading: binding is stored by co-location (each object's cells carry its own colour, from the decoder input on) and
read by selection (G3: the softmax-attention KV, mostly layer 7). This is a post-hoc, exploratory analysis with an
oracle mask; a learned attention probe on token-level features (not saved by E002) would remove the oracle.

## Lesson L6 (2026-12-20)
**Check that a gate's measure can pass under the hypothesis in its most natural form.** c1 was meant to test "binding
is present in the visual tokens", but pooling erases the one thing co-located binding depends on (which cells carry
which features), so the measure could fail even when the hypothesis is true. Before fixing a gate's measure, write
down at least one concrete way the hypothesis could hold and check, on paper or with a synthetic example, that the
measure would detect it.
