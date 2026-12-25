# E026: In normal reading of several photos, does the model answer from the wrong one? (gates G26, G27)

_Pre-registered 2026-12-26, before any execution of `code/qwen/g26.py` on a Qwen model. Do not edit the sections above
"Results" after a run exists._

## Why
The resets and swaps of E007 to E018 concern how Qwen3.5 tells two pictures apart. They do not show that it fails to in
normal use. On drawn look-alike scenes it sometimes does. On real photos, two at a time, E016's registered verdict was "no capture"
at 0.8B and 4B (its threshold: a 15-point drop). On its DOCCI items alone, post hoc, last-photo pairing with another photo
first is 0.89 against 0.94 alone at 0.8B and 0.99 against 1.00 at 4B. The open question is whether more pictures bring it out. The design (a photo shown against not shown) follows
CultureHaystack (Sarkar, WACV 2027 workshops); our own reading of their released answers found wrong-photo choices in 2 of
their 7 models, one hybrid and one attention-only. Their images and data are not used.

## Data (scripts/prep_docci_photos.py)
NaturalBench groups whose photos come from DOCCI (CC BY 4.0): two photos and two questions that the photos answer
differently. So the partner photo's answer is exactly the wrong one. `gate`: 20 two-option groups. `test`: 595 groups, 175
two-option and 420 yes/no, none sharing a photo with the gate.

## Trials (code/qwen/g26.py, plain forward passes, no edit)
Each group gives four target-question pairs. Each pair is asked:

| Condition | Photos shown |
|---|---|
| alone | the target |
| N = 2 and N = 5, **lure** | the target, its partner, and N-2 unrelated fillers |
| N = 2 and N = 5, **control** | the same with an unrelated photo in the partner's place |

Every N has two orders, with the target's and partner's places exchanged. Two formats: **label** (the chat template writes
"Picture k: " and the question names Picture k) and **ordinal** (no labels, the question says the first to fifth image).
Score = logit(Yes) - logit(No), or logit(A) - logit(B), at the first answer position.

## Measure
**capture** = P(wrong | lure) - P(wrong | control) over target-question pairs answered correctly alone in that format, both
orders pooled. 95% bootstrap over components (groups that share a photo), 5,000 resamples, seed 2027.

## Gates
G26 (Qwen3.5-0.8B float32, `gate` groups) and G27 (Qwen3-VL-2B float32, same groups). Each passes if: every trial was run
and finite, the same forward twice agrees to 1e-3, alone accuracy (label) >= 0.65, and the two answer tokens hold at least
0.5 of the probability on average. Capture on the gate groups is printed and decides nothing.

## Test rules
A test run is read only if every trial was run and finite, the repeated forward agrees within 1e-3 (float32) or 0.10
(float16) and alone accuracy (label) is at least 0.65.

**Primary:** Qwen3.5-4B float16, label format, N = 5. Errors from the wrong photo are **shown** if capture >= 0.03 with CI
lower > 0.

Secondary, reported and not deciding: 0.8B and 2B; N = 2; the ordinal format; two-option against yes/no; partner before
against after the target; Qwen3-VL 2B and 4B (same trials, float32 and float16), with the paired difference in capture
between the two families at each size (`e026_rules.py --compare`).

Readings, fixed in advance:
- Primary shown: there is a normal-use problem to fix. Register a fix next, with E025's tag if it passed, against
  delimiter scaling and a prompt that asks the model to name the picture first.
- Primary not shown: no fix is built for Qwen3.5 in this setting. The upper end of the interval is reported as the bound,
  and the paper is an explanation.
- Shown only in the ordinal format or only at a smaller size: reported as exactly that. The user decides what follows.
- "Specific to the hybrid" is claimed only if the primary is shown and the paired difference against Qwen3-VL-4B has CI
  lower > 0. Even then it is consistency with the DeltaNet explanation, not proof: the families differ in more than
  architecture.

## Power
With answers simulated on these trials (10% base error, independent trials) the interval was about +/- 1.5 points, so an
effect of 3 points or more should be detected.

## Prediction
Less than even odds that the primary is shown at 4B: two photos showed no capture (E016), and 4B makes few errors.

## Disclosure
The 175 two-option test groups and the 20 gate groups have not been scored by any earlier experiment. The 420 yes/no
groups were scored before by E016 to E022 in two-photo conditions, never with five photos or against a control. The code was
run on a laptop CPU with tiny random-weight Qwen3.5 and Qwen3-VL models to check that it runs. No Qwen weights were used
and no number from those runs informed a threshold.

## Before the first run
The E007 gate on the new GPU must reproduce (project.yaml, `check_new_hardware`), `uv run python scripts/setup_data.py`
must pass, and the code must be committed. Each run prints seconds per trial. A test run has 42,840 trials.

## Run
```sh
uv run python scripts/run_local.py experiments/E026-wrong-picture/config.gate.yaml results/qwen/E026/gate
uv run python scripts/run_local.py experiments/E026-wrong-picture/config.gate.vl.yaml results/qwen/E026/gate_vl
uv run python scripts/e026_rules.py results/qwen/E026/gate.json results/qwen/E026/gate/out results/qwen/E026/gate_vl/out
uv run python scripts/gate_ledger.py set G26 passed --evidence results/qwen/E026/gate.json   # or: failed, same for G27
uv run python scripts/run_local.py experiments/E026-wrong-picture/config.main.4b.yaml results/qwen/E026/main_4b
# the other test runs: config.main.{08b,2b,vl2b,vl4b}.yaml into results/qwen/E026/main_{08b,2b,vl2b,vl4b}
uv run python scripts/e026_rules.py results/qwen/E026/rules.json results/qwen/E026/main_*/out
uv run python scripts/e026_rules.py --compare results/qwen/E026/compare_4b.json results/qwen/E026/main_4b/out results/qwen/E026/main_vl4b/out
```

## Results
(none yet)
