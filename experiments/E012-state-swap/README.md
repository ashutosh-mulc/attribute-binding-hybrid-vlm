# E012: Can another image's DeltaNet state replace the inherited one? (test scenes, both sizes)

_Pre-registered 2026-12-21, before any run on these scenes. Do not edit the sections above "Results" after a run exists._

## Question
E011 (30 dev scenes, 0.8B) found that replacing the state the second image inherits with the state of an **unrelated**
image keeps the first of two twin images answerable (strict 0.90 -> 0.87), while the reset to a state that has read no
image destroys it (0.07), and that rewinding only the early DeltaNet layers does the same damage as rewinding all.
Do these hold on fresh test scenes at both sizes? And does the unrelated state, together with the question mask, also
answer about the last image when the twin comes first (the condition E011 lacked)?

## Setup (code/qwen/g12.py; its docstring is the exact definition; scripts/e012_rules.py computes the rules)
- First image P, second image Q, prompt format of E007 (no labels). At the start of Q's block the DeltaNet recurrent and
  convolution states are replaced; the attention cache is untouched. **rw**: state after the chat prefix. **sw_other**:
  state after the chat prefix + the next scene's first image. **sw_blank**: the same with a blank image. **rw_early** /
  **rw_rest**: rw only in the first third of the decoder layers / only in the others (0.8B: 0-7; 4B: 0-9).
  **R6**: question and answer tokens cannot attend to P's block.
- recall = question about P, Q = P's colour-swapped twin. pair = question about Q, P = Q's twin.
- Test seeds 3600-3899 (n = 300), unused before. Qwen3.5-0.8B float32 and Qwen3.5-4B float16, Kaggle T4.
- Validity: identities of the first 10 scenes (split, no-op state mix, own-state mix, no-op mask: <= 1e-4 fp32 / 1e-3
  fp16; plain forward: <= 1e-3 / 0.10), every score finite.

## Rules (fixed now; strict accuracy; 95% paired-bootstrap intervals; each model decided separately)

| Rule | Claim | Pass |
|---|---|---|
| S0 | The reset destroys the first-image answer (replicates E009) | recall strict(usual) >= 0.70; usual - rw >= 0.50, CI lower >= 0.40 |
| S1 | An unrelated image's state keeps it | usual - sw_other <= 0.20, CI upper <= 0.25 |
| S2 | Unrelated state + question mask answers about the last image | pair strict(sw_other_R6) >= 0.80 |
| S3 | The swap adds to the mask alone (only where pair strict(usual_R6) <= 0.85) | sw_other_R6 - usual_R6 >= 0.10, CI lower >= 0.05 |
| S4 | The early layers carry the separation | recall usual - rw_early >= 0.50, CI lower >= 0.40 |
| S5 | The other layers are not needed | recall usual - rw_rest <= 0.20, CI upper <= 0.25 |
| S6 | Same with predicative captions | usual >= 0.70, usual - rw >= 0.50, and usual - sw_other <= 0.20 with CI upper <= 0.25 |

What each outcome means for the paper:
- S0 and S1 pass: "not interchangeable with nothing, interchangeable with another image": the second image needs a
  state that has read an image, not the first image's content. The paper says so in place of "a marker".
- S1 fails: the E011 result does not replicate; the paper keeps only the reset result (negative result recorded).
- S2 and S3 pass: the swap contributes to repairing the last image. S2 passes and S3 fails or does not apply: the repair
  is the mask's, and the paper claims no more. The mask depends on which image the question names, so it is a diagnostic,
  not a deployable fix, under every outcome.
- S4, S5: localisation sentence, per model.
No rule is about the harm of an unrelated earlier image; this experiment concerns telling twins apart.

## Cost
E009 measured 10 s (0.8B) and 15 s (4B) per scene on a similar grid: about 1 h and 1.5 h, at most 4 GPU hours together.

## Disclosure (written before any run on the test scenes)
- Hypotheses and thresholds come from E009 (test seeds 3300-3599) and E011 (dev seeds 2100-2129, 0.8B), so they are not
  blind to those numbers. In particular E009 showed the mask alone restores the last image at 0.73 (0.8B) and 0.99 (4B),
  so S3 will probably not apply to 4B. 4B has never been run with sw_other or a layer subset.
- Smoke test before this was written: two dev scenes on a Mac GPU (0.8B); identities printed (all within limits) and the
  S0 line of the rules script (n = 2); no sw, R6 or layer value was read.

## Results
Test seeds 3600-3899, n = 300, Kaggle T4; summaries `results/qwen/E012/main_{08b,4b}/out/g12_summary.json`, rules by
`scripts/e012_rules.py` into `results/qwen/E012/rules_{08b,4b}.json`. Strict accuracy, difference [95% CI].

| Rule | 0.8B (float32) | pass | 4B (float16) |
|---|---|---|---|
| validity | largest identity 3.1e-5, all finite | valid | **I11_split 0.039 > 1e-3 limit: invalid as pre-registered** |
| S0 reset costs | 0.87 -> 0.04, 0.84 [0.79, 0.88] | pass | 1.00 -> 0.03, 0.96 [0.94, 0.98] |
| S1 unrelated state keeps | 0.87 -> 0.85, 0.02 [-0.01, 0.05] | pass | 1.00 -> 0.99, 0.00 [-0.01, 0.02] |
| S2 swap + mask answers last | 0.77 | **fail** (< 0.80) | 1.00 |
| S3 swap adds to mask | 0.77 vs mask alone 0.74, 0.04 [0.00, 0.07] | **fail** | not applicable (mask alone 0.98) |
| S4 early layers carry | 0.87 -> 0.08, 0.79 [0.75, 0.84] | pass | 1.00 -> 0.17, 0.83 [0.79, 0.87] |
| S5 other layers not needed | cost 0.03 [0.01, 0.05] | pass | cost 0.03 [0.02, 0.05] |
| S6 predicative | reset cost 0.88, swap cost 0.05 [0.03, 0.08] | pass | reset 0.86, swap 0.00 |

**Decision, 0.8B:** S0, S1, S4, S5, S6 pass. The second image needs an inherited state that has read an image, not the
first image's content, and the early DeltaNet layers carry it. S2 and S3 fail: a state swap does not repair the last
image beyond what the question mask does alone.

**4B: invalid, no rule decided.** The failing identity compares one chunk with two chunks of the same tokens. That is a
different computation route, like the plain forward (limit 0.10, observed 0.047), but I assigned it the same-route limit
(1e-3) when writing this README. The identities that test the interventions themselves (no-op mix, own-state mix, no-op
mask) are exactly 0. The limit is not changed here: reclassifying it is the human's decision. Numbers are reported as
computed for that decision.

## Amendment after the run (human decision, 2026-12-22)
The split identity (I11_split: one chunk vs two chunks of the same tokens) runs different kernel paths, so it belongs
with the different-route identities, whose float16 limit is 0.10 (as I5 in E007 and I11_plain here); it had been
listed with the same-route ones (1e-3). The human approved the reclassification after seeing the run. Evidence that no
outcome depends on it: the 0.8B float32 value is 3.1e-5; the 4B value 0.039 matches earlier float16 different-route
values (0.031 in G9, 0.055 in E007); the identities of the interventions themselves are exactly 0; and in every rule's
conditions at most 10 of 300 scenes have a strict margin within 0.05 of zero, too few to change any outcome.
`scripts/e012_rules.py` was changed accordingly; the 0.8B outcome is unchanged.

**Decision, 4B (valid after the amendment):** S0, S1, S2, S4, S5, S6 pass; S3 does not apply (mask alone 0.98).
The pattern of 0.8B holds: an unrelated image's state keeps the first-image answer (1.00 -> 0.99), the reset destroys
it (0.03), and the first third of the layers carries it (rewinding only them: 0.17; only the rest: 0.96).

