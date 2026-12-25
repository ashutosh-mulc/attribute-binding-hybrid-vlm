# E025: Is what the inherited state does to the second picture one shared vector? (gate G25)

_Pre-registered 2026-12-26, before any execution of `code/qwen/g25.py` on a Qwen model. Do not edit the sections above
"Results" after a run exists._

## Why
Claim under test ([problem statement](../../notes/2026-12-26-problem-statement.md)): in Qwen3.5 the inherited DeltaNet
state is what tells two pictures apart. Already measured on drawn scenes: resetting it removes the separation (E007,
E012), the state left by an unrelated picture restores it (E012), exchanging the states moves the answer (E015, 0.8B dev;
its test run E018 is pending), and the second picture's attention keys and values carry most of the effect (paper_math,
S battery: 1.13, 1.20 and 0.83 of the first-picture contrast at 0.8B, 2B, 4B).

Not measured: what the change is. Work on binding IDs in attention models finds a content-independent vector that can be
added to activations (Saravanan et al., arXiv 2505.22200, one vision model, one image at a time). If the state's effect on
the second picture is such a vector, it can be strengthened, which is a route to a method. If not, this route gives none.

## Setup (code/qwen/g25.py)
Prompt [chat prefix][image block P][image block Q][question]. `cf` is the cache after Q's block read with the states P
left. `cc` is the same with the recurrent matrices and convolution buffers of every DeltaNet layer set, at Q's block
start, to the state after the chat prefix. The **tag** is the mean of (`cf` - `cc`) over calibration pairs, for the
attention keys and values of Q's tokens in every full-attention layer: one vector per layer and head for all of Q's image
tokens, and one for each of its two delimiters. Keys are averaged before their position rotation and rotated back to each
position when added. Calibration pairs are unrelated: image A of dev scene k first, image A of scene k+1 second.

| Variant | Q's keys and values |
|---|---|
| `usual` | `cf` (normal reading) |
| `rw` | `cc` (reset) |
| `patch` | `cc` with Q's entries copied from `cf` (the upper bound) |
| `tag` | `cc` + tag (primary) |
| `rand` | `cc` + random directions with the tag's norms, drawn per scene (control) |
| `tag_pos` | `cc` + the mean change at each token position (content-free, but not one vector) |
| `tag_img`, `tag_del` | `cc` + tag on image tokens only, on delimiters only |
| `tag_k`, `tag_v` | `cc` + tag on keys only, on values only |
| `neg` | `cc` - tag |
| `swap` | `cf` - tag on Q's tokens and `cf` + tag on P's tokens |

## Data
Rendered colour-swap twins (`code/qwen/scenes.py`). Calibration: dev 2000-2099. Gate: dev 2100-2149. Test: scenes
5500-5799, used by no earlier experiment.

## Measure
Per scene, **pairing** = H > 0, in the arm that asks about the first picture (the arm the reset breaks). The arm that asks
about the last picture is reported. **q(v)** = (pairing(v) - 0.5) / (pairing(usual) - 0.5), the share of normal reading's
above-chance pairing. Chance is the reference because after a reset pairing is already 0.44 at 0.8B (E012): a change that
only wrecked Q's memory would raise it towards 0.5 and would look like a recovery against the reset. Paired bootstrap over
scenes, 5,000 resamples, seed 2027.

## Gate G25 (0.8B float32, dev)
| Check | Pass |
|---|---|
| valid | `I25_zero` (adding zero = reset) <= 1e-4; `I25_true` (adding the scene's own change = patch) <= 1e-3; `I25_unrot` (un-rotated cache keys = the model's keys before rotation) <= 1e-4; `I25_plain` <= 1e-3; in float16: 1e-3, 0.10, 0.02, 0.10; every score finite |
| readable | pairing(usual) >= 0.80 |
| the reset costs | pairing(usual) - pairing(rw) >= 0.20 |
| the upper bound works | q(patch) >= 0.70 |

The values of `tag` and the other variants are printed but do not decide the gate.

## Test (0.8B float32 and 4B float16, scenes 5500-5799)
A run is read only if it is valid, readable, the reset costs and the upper bound works, all as in the gate.

| Rule | Pass |
|---|---|
| T1 the tag restores (primary) | q(tag) >= 0.50 with CI lower >= 0.40 |
| T2 control | q(rand) <= 0.10 |
| T3 exchange (secondary) | pairing(swap) <= 0.25, the answer moves to the other picture |

Readings, fixed in advance:
- T1 and T2 at both sizes: the state's effect on the later picture can be written as one shared vector per layer. Next
  step, only if E026 shows errors: register a test of strengthening it in normal reading, on all items of the set,
  never on a selection of the items the model got wrong.
- T1 and T2 at one size: reported for that size only.
- T1 fails and q(tag_pos) >= 0.50: a content-independent change restores it, but it is not one vector.
- Both below 0.50: the change depends on the second picture's content. No method comes from this route and the paper
  stays an explanation.
- T2 fails: not interpretable.

## Prediction
T2 passes. T1: about even odds at 4B. q(tag_pos) is at least q(tag).

## Limits
Two pictures of the same size, two drawn shapes, one question wording. The tag is estimated on unrelated pairs of the same
kind of picture. T1 passing would not show that the tag helps in normal reading.

## Disclosure
Seen before this registration: the E012 and S battery values quoted above. The code was run on a laptop CPU with a tiny
random-weight Qwen3.5 (8 text layers, width 64) to check that it runs and that the identities hold. No Qwen weights were
used and no number from that run informed a threshold.

## Before the first run
The E007 gate on the new GPU must reproduce (project.yaml, `check_new_hardware`), and the code must be committed.

## Run
```sh
uv run python scripts/run_local.py experiments/E025-tag-vector/config.gate.yaml results/qwen/E025/gate
uv run python scripts/e025_rules.py results/qwen/E025/gate.json results/qwen/E025/gate/out/g25_summary.json
uv run python scripts/gate_ledger.py set G25 passed --evidence results/qwen/E025/gate.json   # or: failed
uv run python scripts/run_local.py experiments/E025-tag-vector/config.main.08b.yaml results/qwen/E025/main_08b
uv run python scripts/run_local.py experiments/E025-tag-vector/config.main.4b.yaml results/qwen/E025/main_4b
uv run python scripts/e025_rules.py results/qwen/E025/rules.json results/qwen/E025/main_*/out/g25_summary.json
```

## Results
(none yet)
