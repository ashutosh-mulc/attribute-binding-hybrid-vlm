# E010: Do "Picture N:" labels change what the DeltaNet-state rewind does to telling two images apart? (gate G10)

_Pre-registered 2026-12-21, before any scored E010 run. A smoke test preceded it (see Disclosure). Do not edit the
sections above "Results" after a run exists. Probe on development scenes, Qwen3.5-0.8B float32, one Mac (CPU)._

## Question
E007 and E009 found that rewinding the DeltaNet state at the second image removes the model's ability to answer about
the first of two colour-swapped twin images (0.8B, test: strict 0.89 -> 0.04; E009 confirmed it on fresh scenes). Those
prompts put the images back to back with nothing between them. Qwen3.5's own chat template has an option
(`add_vision_id`) that writes `Picture 1: ` and `Picture 2: ` before the images, and many multi-image prompts label
their images. Does the finding, and the paper's sentence "resetting memory at image boundaries is not a safe fix",
survive that format?

## Hypotheses (opposed)
- **H-state.** The inherited state is what says which image is which. With labels the rewind still destroys the answer
  about the first image.
- **H-text.** The label text carries which image is which. With labels the rewind costs little.

## Setup (code/qwen/g10.py; its docstring is the exact definition)
- Machinery as E007 (g5.py `Runner`, imported; g7.py is not touched): each image encoded on its own, a prefix, the
  second image's block, then every question text from copies of the cache.
- Formats: **U** = the E007 prompt. **L** = `add_vision_id`: `Picture 1: <image>Picture 2: <image>` (5 label tokens each).
- Wordings: **W1** = the E007 wording (`the first image` / `the last image`); **W2** (format L only) refers to the label
  (`Picture 1` / `Picture 2`). Everything after the image blocks is identical across formats.
- Rewinds, with P the first image and Q the second (the attention cache is never touched; DeltaNet recurrent and
  convolution states are replaced in all 18 layers, as in E007):
  - **rwA**: at Q's `<|vision_start|>`, states := those after the chat prefix and P's label (the E007 definition; Q's
    label is read with P's state).
  - **rwB**: at the start of Q's block, before its label, states := those after the chat prefix only. Q's label and image
    are read from a clean state. **rwB is the primary rewind** (it removes the earlier block's state from the whole
    second block, label included). In format U there is no label, so rwA = rwB = the E007 rewind.
  - **rwB_R6**: rwB, and the question and answer tokens cannot attend to P's block (label included).
- Arms: **recall** (question about the FIRST image P; Q = P's colour-swapped twin) and **pair** (question about the LAST
  image; P = the target's twin), each with the single-image baseline. Quadruple rows = the asked-about image in {A, B},
  columns = captions A, B; strict = H > max(|A|, |B|) (as everywhere). Recall also records the wrong-colour control
  (true caption scored above the same caption with one colour replaced by an absent colour).
- Sample: dev seeds 2100-2129 (30 scenes), one run (`--start 100 --n 30 --device mps`; `scripts/e010_gate.py` also
  merges shards). Contexts run in this tier: twin only (`--ctx twin`). Unrelated-scene contexts are a separate
  descriptive pass (`--ctx other`), run only after the gate is decided, and never decide it.
- Validity (per shard, first scene): split chunk vs one chunk <= 1e-4, no-op state mix <= 1e-4, chunked vs plain HF forward
  <= 1e-3, in both formats; every score finite.

## Gate tier (G10)
Decided only by `scripts/e010_gate.py` (thresholds are first proposals, written without labelled data):

| Check | Pass |
|---|---|
| valid | identities within the limits above, every score finite |
| c1 readable | recall, format L, twin second, no rewind: strict >= 0.70, in W1 and in W2 |
| c2 holds | cost = strict(usual) - strict(rwB) on recall/L/twin, in W1 **and** in W2: cost >= 0.50 with 95% paired-bootstrap CI lower bound >= 0.30 |

Per wording the verdict is computed as **holds** (c2), **rescued** (cost <= 0.20 and CI upper <= 0.35) or **partial**
(anything else). G10 passes iff valid, c1 and c2. Logged, not gating: the rwA cost; the format-U reference cost
(E007 test value 0.85) reproduced in the same session; the pair arm (usual, rwA, rwB, rwB_R6); answer accuracy
(sign of the score), yes-rate, AUC and replacement accuracy per condition.

On pass: the trade-off holds in the labelled format; the state-swap test (does "first image" follow a swapped state?) and
a test-tier labelled run are justified. On fail: **(human)**.
- rescued in W1 or W2: the sentence "resetting memory at image boundaries is not a safe fix" is specific to unlabelled
  prompts and the paper restates it so; run the unrelated-scene pass to see whether labels + rwB remove the harm while
  keeping the images apart (a mitigation).
- partial: report the labelled cost with its interval; (human) decides the framing.
- c1 fails (the model cannot answer about the first image with labels even without a rewind): the cost is
  uninterpretable for that wording; (human) picks another wording.

Cost: a scene with twin contexts is about 190 forward passes. On this Mac's CPU a pass takes about 2 s; on its Apple GPU
(MPS, float32) 0.16 s, so about 30 s per scene and under 20 minutes for 30 scenes. No Kaggle quota.

## Disclosure (written before any scored E010 run)
- Known before this was written: every E006/E007/E009 result in format U, including dev seeds 2100-2149 (G7 ran the
  unlabelled recall and pair arms on them) and test seeds 3000-3599. The thresholds are therefore not blind to the size
  of the unlabelled effect (cost about 0.85), only to the labelled one.
- Post hoc analysis of E007 test scores, 2026-12-21 (answer accuracy, yes-rate, AUC from the saved scores): after the
  twin rewind the model answers yes to about 90% of the questions at both sizes. This is why yes-rate and answer
  accuracy are logged here; it changes no rule.
- rwA and rwB were both defined before any scored run; rwB is primary for the reason given above, rwA is the literal
  E007 definition. Both are reported.
- Smoke tests, 2026-12-21: (1) one full scene (all contexts) ran end to end without error before the context flag and the
  gate script were added; its scores were neither printed nor read; (2) the identity checks of the final script, printed
  and read: largest differences 7.6e-6 (format U) and 5.7e-5 (format L, plain forward), 2.5e-5 (split). No condition
  score from labelled prompts has been seen.
- `scripts/e010_gate.py` was tested on E007 test scores mapped onto the E010 keys: it returns cost 0.850 [0.807, 0.890]
  ("holds"), and "rescued" / "partial" on constructed inputs. No E010 score was used.
- Apple GPU (MPS) float32 on a Mac, not the T4 of E007. The format-U reference runs in the same session on the same
  scenes.
- **Amendment, before any scored result existed (a choice made from timing only).** The first launch used the CPU in
  three shards of 10 scenes. Each shard needed 22 minutes for its first scene (parallel processes did not speed it up),
  so all three were stopped after one scene each. They write their scores only at the end, so no score was saved or seen.
  Device changed to MPS, shards merged into one run of the same 30 scenes; a single prompt scored 2.7e-5 apart on MPS and
  CPU (0.8B, float32). Nothing else changed: same scenes, conditions, thresholds and gate script. The identity checks run
  again on MPS.
- The files were not committed before the run; their sha256 are stored in the run summary.

## Results
Run: `code/qwen/g10.py --start 100 --n 30 --route-n 1 --ctx twin --device mps` (Qwen3.5-0.8B float32, Apple GPU, dev
seeds 2100-2129, 349 s), summary `results/qwen/E010/main/g10_summary.json`, log `results/qwen/E010/main.log`. Gate computed
by `scripts/e010_gate.py` into `results/qwen/E010/gate.json`. Valid: identities 0.0 (format U), 1.7e-5 split / no-op and
2.3e-5 plain (format L), every score finite.

Recall arm (question about the FIRST image, its colour-swapped twin second; strict = share of scenes with all four
comparisons right; "answers" = share of the model's Yes/No answers that are right; "yes" = share of answers that are Yes):

| Format, wording | Condition | strict | answers | yes | AUC | wrong-colour control |
|---|---|---|---|---|---|---|
| U, W1 (E007 prompt) | usual | 0.90 | 0.82 | 0.63 | 0.92 | 1.00 |
| | rewind | 0.07 | 0.48 | 0.88 | 0.48 | 1.00 |
| L, W1 | usual | 0.87 | 0.79 | 0.53 | 0.90 | 1.00 |
| | rwA (at Q's image) | 0.03 | 0.51 | 0.97 | 0.50 | 1.00 |
| | rwB (at Q's block, label included) | 0.17 | 0.51 | 0.94 | 0.58 | 1.00 |
| L, W2 (`Picture 1`) | usual | 0.87 | 0.81 | 0.54 | 0.90 | 1.00 |
| | rwA | 0.03 | 0.50 | 0.97 | 0.49 | 1.00 |
| | rwB | 0.27 | 0.53 | 0.93 | 0.61 | 1.00 |

| Gate check | Value [95% CI] | Pass |
|---|---|---|
| valid | as above | yes |
| c1 readable (L usual strict >= 0.70) | W1 0.87, W2 0.87 | yes |
| c2 cost of rwB, W1 (>= 0.50, CI lower >= 0.30) | 0.70 [0.53, 0.87] | holds |
| c2 cost of rwB, W2 | 0.60 [0.43, 0.77] | holds |
| reference, format U (E007 rewind) | 0.83 [0.70, 0.97] | (E007 test: 0.85) |
| rwA cost, W1 and W2 (logged) | 0.83 [0.70, 0.97] | - |

Pair arm (question about the LAST image, the twin first), logged: usual strict 0.00 (U, W1), 0.00 (L, W1), 0.10 (L, W2);
answers right 0.19, 0.29, 0.39. rwB 0.07 / 0.10 / 0.30; rwB with the question hidden from the first block (rwB_R6) 0.97
in every format (answers right 0.77-0.81).

**Decision: G10 passed** on its pre-registered rules (computed, not judged by eye). In Qwen3.5-0.8B the "Picture 1:" /
"Picture 2:" format does not rescue the first-image answer after the state rewind: with labels the rewind costs 0.70
(W1) and 0.60 (W2) of strict accuracy, against 0.83 without. The three costs have overlapping intervals at n = 30, so
this probe cannot say whether labels help a little. After the rewind the model answers Yes to 93-97% of the questions
about the first image and its AUC is 0.49-0.61, while it still ranks the true caption above a wrong-colour one in every
case: the colours are there, which image has them is not. Labels did not let 0.8B answer about the last image either
(pair, usual: strict 0.00-0.10), so at this size the label text is not used as an index by itself. Limits: dev scenes,
30 scenes, 0.8B only (4B untested), the Picture labels only; a probe, not paper evidence. Unlocks: a test-tier labelled
run and the state-swap test. The unrelated-scene pass (`--ctx other`) has not been run.
