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
Run: Kaggle script kernel `ab-e001-g0b-harness` v1, Tesla T4, torch 2.11.0+cu130, transformers 5.27.1, Python 3.13,
no fla kernels (torch fallback). Commit 9bdf95a. 93 s of compute. Summary: results/qwen/E001/out/g0b_summary.json.

| Check | Result | Pass |
|---|---|---|
| c1 exact paths | per-image features 0.0; hooked 0.0; prefill + continuation 6.3e-5 | yes |
| c2 replacement (T1) | 0.975 (T2: 0.925) | yes |
| c3 channels | 6/6 attention layers (row-sum error 1.8e-7), 18/18 DeltaNet layers, 18 recurrent (1x16x128x128) + 18 conv states, 6 KV layers; same-image cache mix 2.5e-5 | yes |
| c4 tokens | all 7 counts as expected; patch-level positions exact 20/20 (logged: output-level argmax 11/20, top-k IoU 0.34) | yes |
| c5 throughput | 0.089 s per base forward (0.35 s per quadruple); arm D 1792-before 1.6 s; arm E 1792 canvas 4.3 s; peak 4.7 GB | yes |
| c6 independence | max abs delta 3.9e-5 before and after (threshold 1e-5) | **no** |

Logged, not gating (20 dev scenes, T1): pairing 1.00, both choices 0.85, strict 0.80; mean H 6.49 vs mean
max(|A|,|B|) 1.52. Readout attention mass on the image tokens 2-7% per attention layer. Over the 64 image tokens,
log prod(alpha) per DeltaNet layer ranges from -2.0 to -57.4 (mean over heads).
Channel-swap preview on one scene (caption A): A 9.18, B -6.41, A with B's attention KV -6.43, A with B's DeltaNet
state 9.51.

## Gate decision
2026-12-20: **G0b failed on c6** (3.9e-5 > 1e-5); c1-c5 passed. Encoding the target together with a 1792-px blank
image changes its tokens by rounding (different GPU kernel shapes), not by information flow (the vision encoder
attends within each image). Pre-registered rescue applied: arm D encodes every image separately with
`Harness.features`, the same computation as the single-image path (c1: delta 0.0), so the target's tokens are
identical at every N by construction. Unlocking G1 needs a human waiver (ledger rule).

## Waiver and lessons (2026-12-20)
Waived by the user on 2026-12-20 ("Okay lets move to G1 and G3 but we should learn from the failure of G0"). The
failure stays on record (ledger status `waived`, evidence unchanged). What it taught us, and where each lesson is
applied before G1 and G3 run:

- **L1 Measure the noise floor before setting an exactness threshold.** On the T4 in fp32, routes that are
  mathematically identical differ by up to 6.3e-5 in the yes-no logit (cache route, c1) and 3.9e-5 in visual tokens
  (joint encoding, c6). The 1e-5 threshold was set below that floor without measuring it, so c6 could not tell
  rounding from information leakage. Rule from now on: every exactness check measures the floor of the same
  operation, on the same hardware, in the same run, and compares like with like (the same computational route on
  both sides). Applied: G3's identity check compares a mixed-cache continuation with the unmixed-cache
  continuation (same route), not with the plain forward; the route error is logged separately.
- **L2 State tolerances in the units of the decision.** A difference matters only if it can move the score s or the
  interaction H, whose effects are about 1-10 logits (H mean 6.5 here). Every exactness check also logs its effect on
  s and H. Applied: G1 logs how much joint vs per-image encoding moves s and H in the arm-D setting (blank 1792-px
  image before the target, 20 dev scenes). This turns the c6 failure into a measured bound the paper can state.
- **L3 CPU checks do not certify GPU numerics.** c6 was 0.0 on the local CPU smoke test and 3.9e-5 on the T4.
  Numerical checks are decided on the target hardware only; local CPU runs only catch code errors.
- **L4 Test the property the later experiment needs, not a proxy for it.** Arm D needs the target's tokens to be the
  same at every N. Per-image encoding guarantees that by construction (c1: delta 0.0), which made c6 a check of a
  path we do not use. Related, from c4: at the encoder output, object information spreads over most of the 64
  tokens (most-changed token is an object token on 11/20 scenes). Applied: G1's probes read the object cells and
  the whole image, and report both.
