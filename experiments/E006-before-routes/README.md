# E006: Why an image placed before the target weakens its binding: routes and a state rewind (gates G5, G6)

_Pre-registered 2026-12-20, before any G5/G6 run on Kaggle. A 2-scene CPU smoke test had been run and its numbers
seen before this was written; see "Disclosure". Do not edit the sections above "Results" after a run exists._

## Question
In E003 (same 100 dev scenes), a blank 1792-px image placed **before** the 256-px target lowered mean H from 6.10 to
4.42 (-27%), while the same blank placed **after** the target cost 4% (5.83). With the blank after, the caption reads
the same 3,136 extra keys, so the loss is not a dilution of the caption's read (G2's mechanism failed). In a causal
decoder the blank can change the target only while the target's own tokens are processed, through three routes:
1. the Gated DeltaNet recurrent and convolution states the target inherits (they now contain the blank);
2. the target's queries attending to the blank in the 6 softmax-attention layers;
3. the target's M-RoPE positions, shifted by +58 by the blank.

Which route carries the loss, and does removing it at the image boundary fix it?

## Hypotheses
- **HS (state):** the DeltaNet state inherited from the blank changes how the target's tokens are written.
  Predicts: R1_state recovers most of the loss; R2_attn little.
- **HA (attention leakage):** the target attends to the blank while being encoded. Predicts: R2_attn recovers most.
- **HP (position):** the position shift alone reproduces the loss. Predicts: pi_R3 large.
- **HR (caption read):** expected small from E003's after-blank result. Predicts: R6_read recovers a little.

These map onto the four tests proposed in the 2026-12-20 external review: (1) state swap at the target's first
token = R1_state; (2) block the target's attention to the blank = R2_attn; (3) position shift without the blank =
R3_pos; (4) confirmation with a clean target = R5_both (the target processed with neither route from the blank;
the caption still reads the blank) and R7_iso (nothing from the blank reaches the target or the caption; must equal
R3_pos up to rounding, identity I5). R5 recomputes the target at its own positions instead of splicing the clean
run's target KV: keys are cached after RoPE, so a literal splice would shift caption-target relative positions by 58.

## Setup
- Qwen3.5-0.8B, fp32, Kaggle T4; transformers 5.27.1. Dev seeds 2000-2099 (the 100 scenes of E003), 256-px target,
  blank 1792 px (3,136 visual tokens), template T2 (E003's), every image encoded on its own (lesson L4).
- Each condition runs a prefix (all tokens before the target's `<|vision_start|>`; identical for every scene, so it is
  computed once), then the target's tokens, then each caption from copies of the cache. The prefix length (3,141
  with the blank, 3 without) and the target's position offset (+58) are asserted and logged.
- Consistency with E003 (logged, not gated): clean and before should reproduce E003's mean H 6.10 and 4.42.
- Code: code/qwen/g5.py; config: config.gate.yaml.

| Condition | What reaches the target from the blank | What reaches the caption from the blank |
|---|---|---|
| clean | nothing (no blank) | nothing |
| before | state, attention, positions | attention |
| R1_state | attention, positions (DeltaNet states at the target's start from the no-blank prefix) | attention |
| R2_attn | state, positions (target queries masked from every blank key, delimiters included) | attention |
| R5_both | positions only | attention |
| R3_pos | positions only (no blank at all; target and caption keep their after-blank positions) | nothing |
| R6_read | state, attention, positions | nothing (caption queries masked from the blank) |
| R7_iso | positions only | nothing |
| F2_reset | attention, positions (DeltaNet states zeroed at the target's start); F2_reset_clean: same on clean | attention |
| F1_l4, F1_l8 | DelimScaling baseline (Lee et al., ICLR 2026): residual stream at every `<|vision_start|>`/`<|vision_end|>` x lambda after decoder layers 0-3, lambda 4 and 8, not tuned | as before |

Recovery rho_X = (mean H_X - mean H_before) / (mean H_clean - mean H_before). For R3: pi = (mean H_clean - mean
H_R3) / (mean H_clean - mean H_before), the share of the loss the position shift alone reproduces. Paired bootstrap
over scenes (5,000 resamples).

## Gate tier (G5: which route)
| Check | Pass |
|---|---|
| valid | same-route identities I1 (custom mask with nothing blocked vs default mask), I2 (DeltaNet states mixed in from a second prefill of the same prefix), I4 (DelimScaling with lambda 1): max \|delta s\| < 1e-4 on 10 scenes (lesson L1); cross-route identity I5 (R7_iso vs R3_pos, a masked 3,141-key cache vs a 3-key one): max \|delta s\| < 1e-3 over all scores (T4 cross-route rounding was 6.3e-5 in E001; 1e-3 is >1,000x below the loss, lesson L2) |
| c0 | loss = mean H_clean - mean H_before > 0, CI lower bound > 0 |
| c1 | rho_R5 >= 0.70, CI lower bound >= 0.40 (the loss lives in how the target's own tokens are processed) |
| c2 | at least one of rho_R1, rho_R2, pi_R3 >= 0.50 with CI lower bound > 0.20 (one route explains most of it) |

G5 passes if valid, c0, c1 and c2 all pass.

On fail: valid -> harness bug: fix and rerun (measurement fix, recorded). c0 -> E003's effect does not reproduce on
the same scenes: stop, (human). c1 -> the loss is not in the target's own processing: read pi_R3 and rho_R6; (human)
decides whether the before-effect stays in the paper. c2 only -> the routes act jointly: report the joint effect,
no single-route claim.
Unlocks: E006 main tier (test seeds, 4B replication) and the paper's mechanism section.

## Gate tier (G6: the rewind fix)
"Rewind": when a new image's `<|vision_start|>` is reached, restore the DeltaNet recurrent + conv states saved at
the first image's `<|vision_start|>`. In this layout (no text between the images) the saved state is the no-blank
prefix's, so rewind = R1_state exactly. It needs no tuning and leaves the attention KV untouched.

| Check | Pass |
|---|---|
| c1 | rho_R1 >= 0.50, CI lower bound > 0.20 |
| c2 | colour-replacement accuracy under R1_state >= under clean - 0.02 |

G6 passes if valid (as G5), c1 and c2 pass.

On fail: no deployable-fix claim; the zero reset and DelimScaling stay as logged baselines. (human) decides whether
to try a different fix.
Unlocks: the rewind fix in the paper's main tier, which must add a collateral test on a task that needs information
from the earlier image (the blank arm cannot show collateral damage: the blank carries nothing).

## Exploratory arm (no gate): a twin as the earlier image
Template T3 (`Does the last image show "{c}"?`). The image before the target is its colour-swapped twin (opposite
binding), the same image, or image A of the next dev scene. On the twin prior: R1, R2, R5, R6 (caption masked from
the prior), R1+R6, iso (R1+R2+R6), F2 and DelimScaling lambda 8. Logged: H per condition, recovery towards T3_clean,
leakage (other minus twin) and presence (clean minus other) contrasts. Results from this arm can motivate a later
gate; they are not evidence for G5/G6.

## Logged
Answer-position attention shares (target object cells, whole target, blank, first token) per attention layer;
in the target pass, the object cells' shares on the blank, their own image and the first token; replacement
accuracy and all scores per condition; position offset; DelimScaling hit counts; timing.

## Cost
CPU smoke test: about 32 s per scene for both arms. On the T4 (E003/E004 ran 5-10x faster than CPU), 100 scenes
should take 10-20 min plus model loading: budget 0.5 GPU h. No CPU-only analysis runs in the GPU session (lesson L5):
the summary needs only bootstraps of means.

## Disclosure (written before the run)
Before this pre-registration the script was smoke-tested on CPU on 2 dev scenes (2000, 2001), which are inside the
gate sample, and the numbers were seen: rho_R1 1.73, rho_R2 -0.37, rho_R5 1.33, rho_R6 -0.15, pi_R3 0.04, zero reset
-0.90, DelimScaling -1.2 (lambda 4) and -1.7 (lambda 8); twin prior H -3.0 vs 11.0 clean, recovered by R1+R6 and iso.
What they changed:
- G5's checks c0-c2 were written before the first smoke test and are unchanged.
- **G6 was redefined after it.** The first draft gated the zero reset (rho_F2 >= 0.50, plus a collateral check on
  F2_reset_clean); the zero reset hurt on both scenes, so G6 now gates the rewind (R1_state), and F2 is logged only.
- R6_read and R7_iso (blank arm) and R6, R1+R6, iso (twin arm) were added to separate the caption's read.
- After the smoke test and before the GPU run, the identity limits were split: 1e-4 for same-route checks, 1e-3 for
  the cross-route I5 (CPU value 3.6e-5), following lessons L1 and L2.
Two scenes are not evidence, but G5 and G6 are therefore not blind to the direction of the effect. Claims in the paper
must come from the main tier on test scenes.

## Results
_(after the run)_

## Gate decision
_(after the run)_
