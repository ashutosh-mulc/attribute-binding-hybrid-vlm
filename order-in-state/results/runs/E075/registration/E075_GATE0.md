# Gate zero: E075

1. **Question.** Do the findings on the inherited state hold on photographs, with DOCCI photos and their own descriptions?
2. **Already known?** No intervention has been run on these items. E074 only showed that the models answer them.
3. **Who would argue?** Long descriptions instead of short questions, and natural photos with very different content.
4. **What it changes.** A finding that passes its original rule stays in the draft with DOCCI numbers. One that fails is
   narrowed or removed, and recorded in `experiments/LEDGER.md`.
5. **Decision.** The user asked for DOCCI numbers (2026-12-30 and 2026-12-31).

## Registered before any run

- Runs: the scripts of E016, E020, E021, E022, E023, E067 and E068, unchanged, on their photo ("nb") jobs, with the job
  settings of E073. These are the experiments whose CLEVR gates passed. E060 and E062 to E064 are not in this run.
- Data: `data-prep/pairs/docci`. Development: its 100 dev items. Test: its 300 test items, the same for every run.
- Stage 1: dev items. Each original gate rule script must pass. No waiver. For E067 and E068 the scripts report validity
  and completeness separately; as in E073, every job present must be valid.
- Stage 2: test, only for the experiments that pass. Verdicts from the original rule scripts, thresholds unchanged.

## Gate result (2026-12-31)
Rule scripts on the 20 dev jobs (`results/qwen/E075/gate/rules/`): G16 valid at all sizes, G20, G21, G22, G23 pass, G69 and G70 all jobs valid. No waiver was used. Test stage launched: runs 217556 (testA) and 217557 (testB), same job lists as E073.
