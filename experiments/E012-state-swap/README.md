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
