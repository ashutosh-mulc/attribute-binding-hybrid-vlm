# E007: Confirmatory tier for the before-image effects (test scenes; Qwen3.5-0.8B and 4B): gates G7, G8, G9 and main tier

_Pre-registered 2026-12-20, before any E007 run. Local CPU smoke tests used only dev scenes 2000-2002, whose E006
numbers were already known (see Disclosure). Do not edit the sections above "Results" after a run exists. This is
E006's main tier, moved to its own folder so that E006's pre-registration stays frozen._

## Question
E006 (gate tier, 100 dev scenes, Qwen3.5-0.8B) found:
1. A blank image placed before the target lowers binding (mean H 6.10 to 4.42). The loss runs through the Gated
   DeltaNet state the target inherits: restoring that state at the target's start (the rewind) recovers all of it,
   while blocking the target's attention to the blank does not (G5, G6 passed).
2. Exploratory: with the target's colour-swapped twin as the earlier image, the model answers about the last image by
   the earlier image's binding (H -2.29). The question's read of the twin (recovery 0.55) and the inherited state
   (0.31) together account for it (0.97).

Open: do these hold on held-out scenes and in a larger Qwen3.5 (4B: 32 layers, 24 DeltaNet + 8 attention)? Does the
rewind also help when the earlier image is an ordinary unrelated scene, and what does it cost the model's access to
that earlier image?

Scope (D15): Qwen3.5 only. Claims concern routes inside a hybrid model, identified by interventions; no claim
compares hybrids with all-attention models.

## Arms and conditions
Inputs, per-image encoding (lesson L4), prefix caching and interventions as E006 (code/qwen/g5.py, imported by
code/qwen/g7.py). Rewind: at an image's `<|vision_start|>`, the DeltaNet recurrent and convolution states are replaced
by those saved at the first image's `<|vision_start|>` (the 3-token chat prefix); the attention KV is untouched.

| Arm | Template | Images | Conditions |
|---|---|---|---|
| blank | T2 `Does the input show "{c}"?` | target alone, or a blank 1792-px image then the target | clean, before, R1_state (= rewind), R2_attn, R5_both, R3_pos, R6_read, R7_iso, F2_reset, F2_reset_clean, F1_l4, F1_l8 (as E006) |
| pair | T3 `Does the last image show "{c}"?` | earlier image, then the target | earlier = the target's twin, the same image, or image A of the next scene ("other"). Twin: R1, R2, R5, R6, R1+R6, iso, F2, F1_l8 (as E006). Other (new): R1 (rewind), R6 (caption masked from the earlier image), R1+R6 |
| recall (new) | T4 `Does the first image show "{c}"?` | P, then Q; the question is about P | alone (P only); Q = other: as usual, or rewind at Q's start; Q = P's twin: as usual, or rewind (exploratory) |

Recovery rho toward the condition without an earlier image, as in E006. In the recall arm the quadruple's rows are the
first image P in {A, B} of a scene and its columns the captions of A and B; colour replacement uses P's true caption
with object 0's colour replaced by a colour absent from the scene.

## Hypotheses (decision rules fixed now, computed by code as main/M1-M8)
95% paired-bootstrap CIs over scenes (5,000 resamples).

| ID | Claim | Rule | E006 dev value |
|---|---|---|---|
| M1 | A blank earlier image lowers the target's binding | loss = mean H_clean - mean H_before, CI lower > 0 | 1.68 [1.46, 1.90] |
| M2 | ... through the inherited DeltaNet state | rho_R1 >= 0.50, CI lower > 0.20 | 1.23 [1.17, 1.29] |
| M3 | Blocking the target's attention to the blank does not recover it | rho_R2, CI upper < 0.25 | -0.33 [-0.40, -0.27] |
| M4 | The rewind keeps colour recognition | replacement(R1) >= replacement(clean) - 0.02 | 0.99 vs 0.98 |
| M5 | With the twin first, the model answers by the earlier image's binding | mean H_twin < 0, CI upper < 0 | -2.29 [-2.58, -2.02] |
| M6 | Both routes carry it and together account for it | rho_R1R6 >= 0.70 with CI lower >= 0.50; rho_R1 and rho_R6 CI lower > 0 | 0.97; 0.31; 0.55 |
| M7 | An unrelated earlier image lowers binding and the rewind recovers most of it | loss_other = mean H_T3clean - mean H_other, CI lower > 0; rho_other_R1 >= 0.50, CI lower > 0.20 | loss 1.91; rewind not run |
| M8 | The rewind keeps the earlier image readable | mean H_first(rewind) / mean H_first(as usual) >= 0.80 with CI lower >= 0.70, and replacement_first(rewind) >= replacement_first(as usual) - 0.02 | not run |

Validity (main/valid): every score finite (DelimScaling scores excepted and logged, since lambda times the residual
stream can exceed the float16 range); same-route identities I1, I2, I4 (blank arm) and I6, I7 (pair layout: no-op
custom masks vs the default mask; DeltaNet states from a second prefill) below 1e-4 in float32 or 1e-3 in float16;
cross-route identity I5 (R7_iso vs R3_pos) below 1e-3 in float32 or 0.10 in float16. The float16 limits follow lesson
L2: 0.10 is 6% of the smallest effect interpreted (the 0.8B blank loss, 1.7 H units).

Which claims count: M1-M4 once valid (unlocked by G5 and G6). M5-M6 only if G7 passed; M7-M8 only if G8 passed. At 4B
(requires G9) a finding replicates if its rule passes at 4B. Eight rules per model, no multiplicity correction: each
rule is a separate claim, and the effects expected from E006 are several CI widths from their thresholds.

## Gate tier: one Kaggle session (code/qwen/e007_gate.py)

### G7: the twin-first effect on fresh dev scenes
Sample: dev seeds 2100-2149 (n = 50). They were never run in the pair or recall conditions (E002 used them for probes,
E005 to tune log-N scaling on the blank arm). Qwen3.5-0.8B, float32, pair and recall arms.

| Check | Pass |
|---|---|
| valid | I6, I7 < 1e-4; every score finite |
| c1 | mean H_twin < 0, CI upper < 0 |
| c2 | mean H_other > 0, CI lower > 0 (an unrelated earlier image does not flip the answer) |
| c3 | rho_R1R6 >= 0.70, CI lower >= 0.50 |
| c4 | rho_R1 >= 0.10 and rho_R6 >= 0.10, each with CI lower > 0 |

On fail: valid -> harness bug: fix, rerun. c1 -> the twin-first flip does not generalise: the dev observation stays
exploratory and makes no claim; (human) decides the framing. c2 -> any earlier image flips the answer, so the effect
is not about conflicting binding; (human). c3 or c4 -> no route decomposition for the twin case.
Unlocks: claims M5 and M6.

### G8: the rewind with an unrelated earlier image (benefit and collateral)
Same sample and run.

| Check | Pass |
|---|---|
| valid | as G7 |
| c1 | loss_other CI lower > 0, and rho_other_R1 >= 0.50 with CI lower > 0.20 |
| c2 | the first image is readable at all: mean H_first(as usual) CI lower > 0 and its pairing accuracy >= 0.80 |
| c3 | mean H_first(rewind) / mean H_first(as usual) >= 0.80, CI lower >= 0.70 |
| c4 | replacement_first(rewind) >= replacement_first(as usual) - 0.05 (100 trials) |

On fail: c1 -> the rewind is no general fix; the fix claim stays limited to the blank case. c2 -> this template does
not let the model answer about the first image, so the collateral test is uninformative; (human) picks another probe.
c3 or c4 -> the rewind costs the earlier image: no deployable-fix claim; report the trade-off.
Unlocks: claims M7 and M8.

### G9: Qwen3.5-4B in float16 on a T4
4B needs 9.3 GB in 16-bit and 18.6 GB in float32, which does not fit a 15 GB T4; the T4 has no bfloat16, so the 4B
runs in float16. The DeltaNet recurrence, the gated RMSNorm and the attention softmax run in float32 inside the model
(transformers 5.27.1); float16 runs disable reduced-precision matmul reductions. Sample: dev seeds 2000-2009 (n = 10),
all arms. In the same session, 0.8B runs on the same scenes in float32 and float16.

| Check | Pass |
|---|---|
| c1 | every score finite in both float16 runs (DelimScaling excepted, logged) |
| c2 | float16 noise, measured on 0.8B (float16 vs float32, same scenes and session): for clean, before, R1_state, T3_clean, T3_twin and T4_other, \|mean dH\| <= 0.10 and max per-scene \|dH\| <= 0.50 |
| c3 | 4B identities within the float16 limits: same-route max < 1e-3, I5 < 0.10 |
| c4 | 4B does the task: colour-replacement accuracy (clean) >= 0.90 and T3_clean pairing >= 0.80 |
| c5 | 4B feature path: \|s(plain HF forward) - s(per-image features)\| <= 0.05 on 2 single-image prompts (4B's config has no DeepStack; this confirms the harness's injection path) |

Logged: seconds per scene and arm; projected cost of the 4B main tier. On fail: c1-c3 -> float16 is not trustworthy
for 4B: (human) chooses between Qwen3.5-2B in float32 (fits a T4) and 4B in float32 on two T4s. c4 -> 4B does not do
the task with these templates: (human). c5 -> harness bug for 4B: fix, rerun.
Unlocks: the 4B main tier.

The 0.8B float32 run on dev 2000-2009 also checks g7.py against E006 (shared conditions, same scenes, float32,
T4): logged, compared locally after the fetch (expected below 1e-3).

## Main tier
Test seeds 3000-3299 (n = 300), the same scenes for both models; no experiment has used any test seed. From E006's
dev CIs, n = 300 gives half-widths near 0.13 for the loss, 0.04 for rho_R1 and 0.16 for H_twin.
- 0.8B, float32 (config.main.08b.yaml; requires G5, G6). It is launched together with the gate session, because
  G5 and G6 already unlock it; its M5-M8 results count only as G7 and G8 allow.
- 4B, float16 (config.main.4b.yaml; requires G9), launched after G9. If G9's timing projects more than 6 GPU h for
  300 scenes, the 4B run takes the largest multiple of 50 scenes that fits 6 h (a choice made from timing only). If
  fewer than 100 scenes fit, (human) decides between a smaller 4B run, a longer budget and Qwen3.5-2B in float32.
- Validity limits by dtype as above. Logged as in E006, plus per-arm timing.

## Cost
E006 took 13.6 s per scene on the T4 for the blank and pair arms; the new conditions should add about 3 s, so the
0.8B main tier is about 1.5 GPU h. Gate session: about 0.5 GPU h. 4B: projected by G9, capped at 6 GPU h. Total at
most 8 GPU h; 25.5 h of this week's Kaggle quota remained on 2026-12-20 (reset 2026-12-26 00:00 UTC).

## Disclosure (written before any E007 run)
- G7's thresholds were written after E006's exploratory twin numbers on dev 2000-2099 were known; G7 runs on dev
  2100-2149, where no pair or recall condition has run.
- M7's first part (an unrelated earlier image lowers H: 5.52 to 3.61 on dev) was seen in E006. The rewind with an
  unrelated earlier image (G8 c1, M7) and the whole recall arm (G8 c2-c4, M8) have never been run.
- Before launch, g7.py was smoke-tested on CPU on dev scenes 2000-2002 (inside E006's sample). It reproduces g5.py on
  scene 2000 exactly (24 shared conditions, max |ds| = 0.0); identities I1, I2, I4, I6, I7 = 0.0, I5 = 4.4e-5;
  feature path 0.0. Every threshold above was written before these runs. Numbers seen (one or two scenes, no
  statistical meaning): scene 2000 (all arms; with one scene "other" wraps to the scene itself, so its "other" numbers
  are not about an unrelated image): loss 0.75, rho_R1 1.97, rho_R2 -0.68, H_twin -3.91, rho_twin_R1R6 0.98. Scenes
  2001-2002 (pair and recall arms): rho_other_R1 0.92, rho_other_R6 0.00, rho_other_R1R6 0.97; recall ratio
  rewind / as usual 0.88 with an unrelated Q, and -0.08 with P's twin as Q (exploratory case; no rule added for it).

## Results

### Gate tier
Run: Kaggle script kernel `ab-e007-gates` v1, Tesla T4, commit f34e263, transformers 5.27.1, no fla kernels; four
g7.py runs in one session, all exit 0 (wall 565 + 210 + 220 + 352 s). Summary:
results/qwen/E007/gates/out/e007_gate_summary.json (per-run summaries beside it); log:
results/qwen/E007/gates/ab-e007-gates.log.

**G7 and G8** (Qwen3.5-0.8B, float32, dev 2100-2149, n = 50; identities I6 = I7 = 0.0):

| Condition (T3: about the last image) | Mean H [95% CI] | Pairing | Strict |
|---|---|---|---|
| no earlier image (T3_clean) | 5.89 [4.94, 6.82] | 1.00 | 0.96 |
| the same image first | 6.71 [5.78, 7.59] | 1.00 | 0.96 |
| an unrelated scene first (other) | 3.65 [2.89, 4.45] | 0.94 | 0.70 |
| other first, rewind | 6.02 [4.94, 7.13] | 1.00 | 0.88 |
| the colour-swapped twin first | **-2.41 [-2.79, -2.04]** | 0.04 | 0.00 |

| Recovery toward T3_clean [95% CI] | Twin first | Other first |
|---|---|---|
| R1 rewind | 0.32 [0.29, 0.35] | **1.06 [0.90, 1.25]** |
| R6 caption masked from the earlier image | 0.54 [0.51, 0.57] | -0.16 [-0.30, -0.06] |
| R1 + R6 | **0.96 [0.95, 0.97]** | 0.93 [0.90, 0.97] |
| (twin only) R2 -0.08, R5 0.30, iso 1.00, zero reset 0.30, DelimScaling 0.01 | | |

| Recall arm (T4: about the first image P) | Mean H [95% CI] | Pairing | Replacement |
|---|---|---|---|
| P alone | 6.47 [5.47, 7.45] | 1.00 | 1.00 |
| P, then an unrelated Q | 5.31 [4.59, 6.01] | 1.00 | 1.00 |
| P, then an unrelated Q, rewind at Q | 4.98 [4.11, 5.87] | 0.96 | 0.96 |
| P, then P's twin (exploratory) | 3.75 [3.26, 4.22] | 1.00 | 1.00 |
| P, then P's twin, rewind (exploratory) | **-0.25 [-0.42, -0.09]** | 0.34 | 1.00 |

Rewind / as usual: 0.94 [0.84, 1.03] with an unrelated Q; -0.07 [-0.11, -0.03] with P's twin as Q.

| Gate | Check | Result | Pass |
|---|---|---|---|
| G7 | valid | I6 = I7 = 0.0, all finite | yes |
| G7 | c1 | H_twin -2.41 [-2.79, -2.04] | yes |
| G7 | c2 | H_other 3.65 [2.89, 4.45] | yes |
| G7 | c3 | rho_R1R6 0.96 [0.95, 0.97] | yes |
| G7 | c4 | rho_R1 0.32 [0.29, 0.35]; rho_R6 0.54 [0.51, 0.57] | yes |
| G8 | c1 | loss_other 2.24 [1.72, 2.74]; rho_other_R1 1.06 [0.90, 1.25] | yes |
| G8 | c2 | H_first 5.31 [4.59, 6.01], pairing 1.00 | yes |
| G8 | c3 | ratio 0.94 [0.84, 1.03] | yes |
| G8 | c4 | replacement 0.96 vs 1.00 (limit: drop <= 0.05) | yes |

**G9** (dev 2000-2009, n = 10, all arms):

| Check | Result | Pass |
|---|---|---|
| c1 | every score finite in 0.8B float16 and 4B float16 (DelimScaling also finite) | yes |
| c2 | 0.8B float16 vs float32: \|mean dH\| <= 0.016 and max per-scene \|dH\| <= 0.12 over the six conditions | yes |
| c3 | 4B same-route identities 0.0; I5 0.031 | yes |
| c4 | 4B replacement (clean) 1.00; T3_clean pairing 1.00 | yes |
| c5 | 4B feature path 0.0 | yes |

4B speed: 26.6 s per scene, so 2.2 GPU h for 300 test scenes; the 4B main tier keeps n = 300.

Regression (pre-registered, checked locally): the 0.8B float32 run on dev 2000-2009 reproduces E006's scores exactly
(max |ds| = 0.0 over the 23 shared conditions). In T3_other the 10th scene differs by design: its unrelated image is
the next scene of the run's list (2000 after wrapping here, 2010 in E006).

Logged, not gated: 4B on dev 2000-2009 (n = 10; mean H). The before-image effects reverse sign at 4B:

| | clean | before | R1 rewind | R2 | R5 | T3_clean | twin first | same first | other first | other, rewind |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.8B float32 | 6.06 | 4.31 | 6.32 | 3.91 | 6.03 | 5.92 | -2.25 | 6.46 | 3.88 | 6.62 |
| 4B float16 | 7.85 | 9.14 | 7.98 | 8.62 | 7.79 | 8.30 | 7.80 | 15.62 | 16.24 | 7.42 |

Recall at 4B: P alone 8.04, then an unrelated Q 17.25, with the rewind 6.05; then P's twin 13.11, with the rewind
-1.36. At both sizes the rewind returns the last image's H to its single-image level, whether the earlier image
lowered it (0.8B) or raised it (4B).

### Main tier, Qwen3.5-0.8B (float32)
Run: Kaggle script kernel `ab-e007-main-08b` v1, Tesla T4, commit f34e263, transformers 5.27.1; test seeds
3000-3299 (n = 300), all arms; 18.0 s per scene, wall 5,447 s. Summary: results/qwen/E007/main_08b/out/g7_summary.json;
log beside it. Validity: identities I1, I2, I4, I6, I7 = 0.0, I5 = 3.2e-5, feature path 0.0, all scores finite
(DelimScaling too): **main/valid passed**.

| Rule | Result [95% CI] | Pass |
|---|---|---|
| M1 blank-before loss | 1.93 [1.80, 2.06] (H 6.23 -> 4.30) | yes |
| M2 rewind recovers it | rho_R1 1.20 [1.17, 1.23] | yes |
| M3 blocking target-to-blank attention does not | rho_R2 -0.29 [-0.32, -0.26] | yes |
| M4 rewind keeps recognition | replacement 1.000 (R1) vs 0.998 (clean) | yes |
| M5 twin first flips the answer | H_twin -2.51 [-2.68, -2.35]; pairing 0.02 | yes |
| M6 both routes, together all | rho_R1R6 0.96 [0.95, 0.96]; rho_R1 0.32 [0.31, 0.33]; rho_R6 0.54 [0.53, 0.55] | yes |
| M7 unrelated earlier image lowers H; rewind recovers it | loss 2.09 [1.88, 2.31]; rho_other_R1 1.06 [0.99, 1.14] | yes |
| M8 rewind keeps the first image readable | H ratio 0.94 [0.90, 0.97] passes, but first-image replacement accuracy drops 0.992 -> 0.917 (limit: drop <= 0.02) | **no** |

Other values (test, n = 300): R5 1.00 [0.98, 1.02]; position pi_R3 0.02; caption read R6 0.08 [0.06, 0.11]; zero reset
-0.01 [-0.07, 0.05] and on clean H x0.80 [0.79, 0.82]; DelimScaling lambda 4 / 8: -0.47 / -0.68 (strict rises to 0.85
from 0.81 while H falls, as on dev). Twin first: R2 -0.07, iso 1.00, DelimScaling 0.01. Other first: caption read R6
-0.15. Answer-position attention of layer 7 on the target's object cells: 0.0020 clean, 0.0006 before, 0.0017 rewind.
Recall arm: P alone 6.25, then an unrelated Q 5.22, with the rewind 4.90; exploratory, P then its twin 3.69, with the
rewind **-0.18 [-0.24, -0.12]** (pairing 0.40).

Reading (0.8B): every E006 dev finding replicates on held-out test scenes at nearly the same values (M1-M7). The
rewind is a full fix for the target (blank or unrelated earlier image), but not a free one: after a rewind the model
still ranks the first image's own binding over its twin's (H ratio 0.94), yet it rejects a wrong-colour caption about
the first image less reliably (replacement 0.917 vs 0.992), and when the later image is the first image's twin it
loses the first image's binding entirely (exploratory). No deployable-fix claim; the rewind is reported as a
diagnostic intervention with a measured cost.

### Main tier, Qwen3.5-4B (float16)
Run: Kaggle script kernel `ab-e007-main-4b` v1, Tesla T4, commit a06829f, transformers 5.27.1; test seeds 3000-3299
(n = 300), all arms; 25.8 s per scene, wall 7,856 s. Summary: results/qwen/E007/main_4b/out/g7_summary.json; log beside
it. Validity: same-route identities 0.0, I5 = 0.055 (float16 limit 0.10), feature path 0.0, all scores finite:
**main/valid passed**. Pairing is 1.00 in every no-twin condition, so at 4B H differences are differences in margin,
not in which pairing wins.

| Rule | 4B result [95% CI] | Pass | 0.8B |
|---|---|---|---|
| M1 blank-before loss | -1.65 [-1.75, -1.54]: the blank **raises** H (7.53 -> 9.18) | no | yes |
| M2 rewind recovers it | undefined (no loss); the rewind returns H to 7.98 | no | yes |
| M3 blocking target-to-blank attention does not | undefined (no loss); R2 8.64 | no | yes |
| M4 rewind keeps recognition | replacement 1.00 vs 1.00 | yes | yes |
| M5 twin first flips the answer | H_twin 8.27 [7.80, 8.76] vs 7.92 alone; pairing 0.97 | no | yes |
| M6 routes of the flip | undefined (no flip) | no | yes |
| M7 unrelated earlier image lowers H | loss -8.05 [-8.30, -7.81]: it **doubles** H (7.92 -> 15.97) | no | yes |
| M8 rewind keeps the first image readable | H ratio 0.33 [0.32, 0.34]; replacement 1.00 -> 0.938 | no | no |

What holds at both sizes: an earlier image changes the last image's binding margin through the inherited DeltaNet
state, and the rewind returns it to the single-image level (blank: 4B 9.18 -> 7.98 vs 7.53 alone; unrelated: 15.97 ->
7.18 vs 7.92; 0.8B 4.30 -> 6.61 vs 6.23 and 3.66 -> 5.88 vs 5.75). Position (R3 7.54) and the caption's read (R6 8.72)
do not carry the 4B blank effect either. The rewind's cost to the earlier image is larger at 4B (first-image H x0.33;
with P's twin as Q, -1.01 [-1.14, -0.87], pairing 0.17).

Twin first at 4B, exploratory: no flip, but rewinding the state alone collapses the last image's binding (H 0.60,
pairing 0.70), while also masking the caption from the twin restores it (R1+R6 7.28; R6 alone 8.36). At 4B the
inherited state counteracts the caption's read of the twin; at 0.8B it adds to it.

Answer-position attention on the target's object cells falls with the blank at 4B too (layer 7: 0.0048 -> 0.0020;
layer 31: 0.0121 -> 0.0030; rewind 0.0037, 0.0068) while H rises, so the attention-share account given for 0.8B does
not explain 4B behaviour.

Reading: the before-image effects of 0.8B (loss, twin flip, unrelated-image loss) do **not** replicate at 4B; their
sign reverses. The replicating finding is the route: cross-image influence on binding enters through the DeltaNet
state at both sizes, and its sign depends on model size. The rewind isolates images at both sizes and costs the
earlier image at both sizes (more at 4B).

## Gate decision
2026-12-20: **G7, G8 and G9 passed** on their pre-registered criteria.
- G7: the twin-first flip replicates on 50 fresh dev scenes at nearly E006's values (flip in 96% of scenes; state
  0.32 and caption read 0.54, together 0.96). Claims M5 and M6 may count in the main tier.
- G8: with an unrelated earlier image, the rewind recovers the whole loss (1.06) and keeps 94% of the first image's
  binding readable, at a cost of 0.04 in first-image replacement accuracy (within the gate's 0.05; the main tier's
  rule M8 allows 0.02). Claims M7 and M8 may count. Exploratory and important for any "fix" claim: when the second
  image is the first image's twin, the rewind flips the answer about the first image (3.75 to -0.25), at 4B too.
- G9: float16 is safe for 4B on the T4; the 4B main tier runs on 300 test scenes. The 10 dev scenes suggest the
  0.8B effects do not replicate at 4B in sign (rules M1, M5, M7 would fail there), while the rewind still returns
  the single-image level. The 4B main tier decides this on test scenes; whatever it shows, the paper reports it.
