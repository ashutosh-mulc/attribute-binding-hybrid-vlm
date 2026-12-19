# E001: Qwen3.5 harness (gate G0b)

_Pre-registered 2026-12-19, before any Qwen run. Do not edit the sections above "Results" after a run exists._

## Question
Can we run Qwen3.5-0.8B on a Kaggle T4 with exact, readable access to both read channels (gated softmax
attention, Gated DeltaNet), sane yes/no scoring, known visual-token counts and positions, and target-image tokens
that are unchanged by an extra blank image (needed for the decoder-controlled N arm)?

## Hypothesis
All six checks pass with the default settings (fp32, eager text attention, sdpa vision attention, torch fallback
kernels for the DeltaNet).

## Setup
- Model `Qwen/Qwen3.5-0.8B`, fp32, transformers 5.27.1, thinking disabled in the chat template.
- Score s(x, c) = logit("Yes") - logit("No") at the first answer token.
  T1 = `Does this image show "{c}"? Please answer yes or no.` (gating); T2 = `Does the input show "{c}"? ...` (logged;
  intended for multi-image prompts in arm D).
- Scenes: code/qwen/scenes.py, dev seeds 2000-2019, 256-px canvas, prenominal captions.
- Code: code/qwen/g0b.py; config: config.gate.yaml.

## Gate tier (G0b)
| Check | Pass |
|---|---|
| c1 exact paths | plain HF forward = per-image-feature forward = hooked forward = prefill + continuation, max abs delta of the yes-no logit < 1e-4 over 5 scenes |
| c2 scoring sanity | colour-replacement choice (T1) >= 0.90 over 40 decisions |
| c3 channels readable | 6/6 attention layers give probabilities (rows sum to 1 within 1e-4); 18/18 DeltaNet layers give finite alpha, beta, raw read, gate, gated output; recurrent + conv states and attention KV present in the cache; swapping a channel between two caches of the same image changes the score < 1e-4 |
| c4 tokens | post-merge token counts = (side/32)^2 for 256/512/1024/1792 canvases and 448/896/1792 blanks; the merged tokens whose patch embeddings change when objects are drawn are exactly the cells with object pixels, 20/20 scenes (amended A1, see below) |
| c5 throughput | 4 base forwards (one quadruple) < 5 s; arm D / arm E timings and peak memory logged |
| c6 independence | target-image tokens max abs delta < 1e-5, encoded alone vs together with a blank 1792-px image (before and after) |

On fail: c1 -> transformers version / kernel fallback, then re-run; c2 -> prompt format, then (human); c4 counts ->
adjust canvas sizes; c6 -> arm D uses per-image encoding (the harness's `features`), recorded; anything else (human).
Unlocks: G1 and all further Qwen engineering.

Cost: ~0.5 GPU h (T4).

## Amendment A1 (2026-12-19, before the gate run)
A local CPU smoke test (2 scenes, not the gate) showed that after the vision encoder the change caused by drawing
the objects spreads over almost all 64 tokens (output-level argmax hit 1/2, top-k IoU 0.39), so "the most-changed
output token is an object token" cannot verify token positions. c4's position check is replaced by an exact local
test: the merged tokens whose *patch embeddings* (before any vision attention) change are exactly the 32-px cells
containing object pixels, on 20/20 scenes. The output-level hit rate and IoU are still logged. Count checks are
unchanged. Same smoke test: c1, c2, c3, c6 passed on CPU. The amended position check, being deterministic, was
also run locally on CPU on the gate's 20 dev scenes before the gate run: 20/20 exact.

## Results
_(to be filled after the run)_

## Gate decision
_(to be filled after the run)_
