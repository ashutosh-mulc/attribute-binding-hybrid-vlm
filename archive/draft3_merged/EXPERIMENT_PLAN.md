# Experiments to broaden the merged paper (plan, 24 Dec 2026, not yet pre-registered)

Thresholds below are first proposals written without data. They need review before any README is frozen.
Model runs go on Kaggle only. IDs E030 to E036 and scene seeds 6000 to 6999 are proposed so that nothing collides with
E020 (4000-4299), E021 (4300-4599), the U battery (4600-4799, reserved by the Lean session), E022 (4900-5199) and E023
(5200-5499). NaturalBench order[1200:1450] is already claimed by E022 and E023, so none of mine uses NaturalBench.

## What the paper has to defend (claim chain)
1. Part A: the joint patch rule recovers colour on rendered pairs (99.0 and 98.8 strict, CLIP B/32 and B/16).
2. Part A: local scoring helps ColorSwap (+31.9 to +42.0 strict).
3. Part A: the probe and subspace statements hold beyond one split protocol.
4. Part A: the rule scales past two objects and the failure on pattern and size is not an artefact of the encoders chosen.
5. Part B: order words need the inherited state (E019 to E024, queued by the paper_v3 session).
6. Part B: this is a property of hybrid models, not of one Qwen3.5 recipe.

## Known weakness that ranks first
Claims 1 and 2 have no code and no result file in the repo (DECISIONS D9, risk 1). Every Part A headline number is
untraceable. This is cheap to test and the most damaging if it fails, so it is gate G30.

## Experiments, kill order, gates
| ID | Question | Gate (sample, pass, on fail) | Unlocks |
|---|---|---|---|
| E030 rebuild | Do the joint rule, its shuffled-map and additive-query controls and the pooled score give the paper's numbers from code in the repo? | G30: 7 encoders, 100 fresh rendered scenes (seeds 6000-6099). Pass: additive max strict >= 0.90 for B/32 and B/16, pooled <= 0.10, shuffled map <= 0.60, H/A/B identities (strict <= pairing, strict <= choice) hold in every row. Fail: the abstract's numbers change, report what the rebuild gives, human decides | E031, E033, E034 |
| E032 probes | Do probes generalise to unseen colour-shape combinations, and how sensitive are principal angles to the rank? | No gate (embedding only, minutes, same cost as a gate). 36 combinations, 6 held out whole, twins and caption strings grouped. Ranks 2 to 64, bootstrap over scenes, 1,000 random subspaces | none |
| E031 ColorSwap | Where do the gains come from? | G31: all 1,000 pairs (about 1 minute per model). Pass: full-set strict gain within 5 points of +31.9, +41.3, +42.0 for the three models. Report separately on the 689 extracted and 311 fallback pairs: pooled, full-phrase max, additive shared, independent selection per token (ABE-CLIP style), independent minus shared (ConstraintBind style). Comparators are labelled "style" unless official weights exist. Fail: drop the +31.9 to +42.0 claim | the matched-comparator paragraph |
| E033 more objects | Does the joint rule survive three and four objects? | G33: 30 scenes per N in 2, 3, 4, built by extending code/synth.py (engineering held until G30 passes). Pass: additive shared strict at N=3 >= 0.50 and pooled <= 0.20. Fail: state that the rule is a two-object result | SABER-style paragraph |
| E034 breadth | Do more encoders and attributes change the picture? | Two larger or newer encoders (names verified at build) on the E030 rig, plus CompoSET colour and material swaps if the data are public. Gate: 20 scenes, same identities. Fail: drop the item | none |
| E035 three images | Does "first / second / third" depend on the inherited state with three images? | G35: 20 twin scenes at 4B and 0.8B (seeds 6100-6119), reset at block 2 and at block 3, other-image donor. Pass: D17 identities, usual "both" >= 0.60. Fail: ordinals beyond two are not followed, report | test tier 300 scenes per size (seeds 6100-6399), about 1.3 h per size |
| E036 second hybrid family | Is the state dependence specific to Qwen3.5? | G36a (no GPU): read the modelling code, confirm per-layer states can be saved and restored. G36b: 30 twin scenes, prefix re-run from a saved state reproduces logits within 1e-3 and usual "both" >= 0.60. Candidates: LFM2-VL-1.6B (gated short convolutions with attention, native in transformers, no recurrent matrix) and InfiniteVL (Gated DeltaNet with sliding-window attention, Apache-2.0). Pre-registered prediction for LFM2-VL: reset does NOT remove the word effect (its state is a short convolution cache), which would separate recurrent matrices from convolution state across families. Fail at G36a or G36b: report "could not instrument", no test | test tier 300 scenes |

## Kill order and dependencies
G30 first (cost about 15 minutes), then E032, G31, G35, G36a in parallel, then G33, G34, G36b. E033 engineering waits for G30.
If G30 fails, E031 to E034 pause until the human decides what Part A claims.

## Cost and quota
Kaggle GPU quota: 104,058 s used of 108,000 s, refresh 26 Dec 00:00 UTC, so about 1.1 h is left now.
The paper_v3 gates G22 to G24 alone need about 52 minutes of it. I propose to start nothing of mine before the refresh.
Queued from other sessions (their estimates): E021 test 3 h, E022 3 h, E023 2.5 h, E024 1.3 h, plus E020 rerun and E018.
This plan adds about 8 GPU-hours: encoder tier (E030 to E034) 2.5 h, E035 2.6 h, E036 3 h if it passes the gate.
Together this is about 20 to 24 of the 30 hours of the week of 26 Dec. Above 24 hours total I ask the human.

## Decisions that are the user's
1. A non-hybrid control (Qwen3-VL) would show whether the order-word route is hybrid-specific. DECISIONS D15 excluded it.
2. Which second family to try first, LFM2-VL (recommended, native in transformers, informative either way) or InfiniteVL.
3. Whether to cut Part A to the claims E030 and E031 confirm, if either gate fails.
