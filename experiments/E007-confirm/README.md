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
(after the runs)

## Gate decision
(after the runs)
