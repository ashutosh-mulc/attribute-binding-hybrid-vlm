# Theory tests for the math paper (T1-T3)

_Pre-registered 2026-12-22 12:20 IST, before any scored T run. Do not edit the sections above "Results" after a run
exists. Dev scenes only (seeds 2000-2149), Qwen3.5-0.8B float32, this Mac's Apple GPU (MPS), no Kaggle quota. These
runs belong to the math paper (paper_v4_math); they are not entered in experiments/gates.yaml, which another session
is editing. Scripts in this folder import code/qwen (g5.py Runner, g10.py Probe/encode, harness, scenes, metrics)
and change nothing shared._

Each test turns a Lean-verified statement (paper_v4_math/BindingTheory) into a measurement. A theorem about the
formal model is exact; whether the real network is an instance of the formal model is what T1.0 and T3.a check.

## T1 Order symmetry and the channels that carry order (t1_symmetry.py)

**Theorem (Hybrid/Layout.lean, `order_symmetry`).** If both images start from the prefix state (rewind at the second
image), the second image cannot attend to the first (image mask), the question starts from the prefix state (rewind
at the question) and the two image slots have the same positions (tie), then exchanging the two images changes no
hidden state of the question. With twins this gives H = A = 0 exactly (`Quadruple.order_blind`).

Four switches, each closing one channel by which the question can learn which image came first: **yst** (the state
the second image inherits; closed = rewind), **att** (second image's attention to the first; closed = image mask),
**zst** (the state the question inherits; closed = rewind at the question's first token), **pos** (positions;
closed = the second block gets the first block's M-RoPE ids). Configurations: `null` (all closed), `open_X` (only X
open), `rw` (only yst closed: the E007 rewind), `usual` (all open). Arms: recall (question about the first image, twin
second, wording "the first image") and pair (question about the last image, twin first, "the last image"). Format U.
Dev seeds 2100-2129 (`--start 100 --n 30`).

Predictions (written before any T1 score):
- **T1.0 exact null.** In `null`, for every scene and caption, |s(A,B;c) - s(B,A;c)| <= 1e-4 (float32 on MPS), in both
  arms. Hence |H| and |A| <= 1e-4 for every scene. A failure means the formal model misses a channel of the
  implementation (or the code is wrong): the theorem is not falsified, its premise is.
- **T1.1 the inherited state is the main order channel.** recall: mean H(open_yst) >= 0.5 * mean H(usual), CI lower
  bound > 0.
- **T1.2 the other channels carry little.** recall: |mean H(open_pos)|, |mean H(open_att)|, |mean H(open_zst)| each
  <= 0.25 * mean H(usual).
- **T1.3 the 0.8B "primacy" is a preference for the unmarked image.** pair: mean H(open_yst) < 0 (with only the state
  channel open, the answer about the last image follows the first, as in `usual`).
- Logged: H, strict, pairing, yes-rate, AUC for every configuration and arm; `rw` and `usual` reproduce E015 on the
  shared scenes (|diff of mean H| <= 0.05, a code-path check, not a prediction).

## T2 Can a layer-restricted rewind remove the harm and keep the separation? (t2_layers.py)

**Theorem (Decoupling.lean, `orthogonal_supports`, `effects_surjective_iff`).** To first order, a state edit can
remove the leak without touching separation iff the two gradients are not collinear on the edits allowed; if the
leak is carried by one set of coordinates (layers) and an edit touches only the others, the edit leaves the binding
margin unchanged. E011/E012 found separation carried by the DeltaNet layers 0-7 (rw_early destroys it, rw_rest does
not). Where is the harm?

Arms (format U, wording W1, dev seeds 2100-2129): **harm**: an unrelated scene O (image A of the next scene) first,
target T second, question about the last image, rows = T in {A, B}; conditions usual, rw, rw_early (layers 0-7),
rw_mid (8-15), rw_late (16-23), rw_rest (8-23), each also with the question mask on O (R6). **alone**: T alone, same
wording. **recall**: twin second, question about the first image; usual, rw, rw_early, rw_mid, rw_late, rw_rest.

Recovery of the harm by X: rho_X = (H_X - H_usual)/(H_alone - H_usual) (no-mask and R6 versions; the R6 version uses
alone and usual_R6). Separation cost of X: strict_recall(usual) - strict_recall(X).

Readings (rules fixed now; 95% paired bootstrap over scenes):
- **layer-decoupled** if some X in {rw_mid, rw_late, rw_rest} has rho_X >= 0.5 with CI lower >= 0.25 (no-mask or R6)
  and separation cost <= 0.10 with CI upper <= 0.20. A training-free partial rewind would then exist for this task.
- **shared** if rw_early has rho >= 0.5 (CI lower >= 0.25) and every X in {rw_mid, rw_late, rw_rest} has rho <= 0.25.
  Harm and separation then live in the same layers, the title claim at the level of layers.
- **mixed** otherwise.
No prediction is made between these readings: the theory says what decides it, not which way it goes. (If the harm
is too small on these 30 scenes to measure, i.e. CI of H_alone - H_usual includes 0, T2 is uninformative.)

## T3 The delta rule in the real model (t3_state.py)

No question passes: the chat prefix and one image block, with the DeltaNet kernel's inputs recorded (keys, values,
queries, gates; wrapper around transformers' `torch_chunk_gated_delta_rule`, which runs on MPS).

- **T3.a the formal recurrence is the implementation.** Recomputing each head's state with
  `S <- a S (I - b k k^T) + b v k^T` (float64, from the recorded inputs, keys l2-normalised as in the kernel) reproduces
  the model's state after the block: max relative Frobenius error <= 1e-4 over layers and heads.
- **T3.b affine response in the wild (`DeltaRule.run_sub`).** Start one layer's recurrent matrix from two states S, S'
  (the prefix state and the state after a blank image), keep the block's tokens: the end states differ by exactly
  (S - S') Phi, Phi the transfer operator built from the recorded keys and gates: relative error <= 1e-4.
- **T3.c what an image cannot erase (`DeltaRule.finrank_untouched`, `transfer_apply_of_orth`).** Per head: the rank of
  the block's keys (<= 66 < d_k = 128 for a 256-px scene), the total decay Gamma, and the share of an inherited
  offset's energy that survives the block on the keys' orthogonal complement vs on their span. Prediction: rank < 128
  in every head (at least 62 untouched directions), and on the orthogonal complement Phi = Gamma * I to 1e-6.
- **T3.d where the mark lives.** Delta_X = S(prefix + X) - S(prefix) for 30 scenes, their twins and a blank. Per
  layer: mean cosine between Delta of different scenes (sharedness), between scene and blank, and effective rank.
  Prediction: sharedness is higher in DeltaNet layers 0-7 (where separation lives) than in layers 16-23; the blank's
  Delta has lower effective rank than a scene's (a constant stream writes a near rank-one mark, `run_replicate_key`).

## Disclosure
- Known before this was written: E007-E015 results (dev and test), including E011 (dev 2100-2129: sw_other, sw_blank,
  layer thirds on the recall and pair arms) and E015 (dev 2100-2149: usual, rw, markP, swap). T1's `rw` and `usual`
  configurations, and T2's recall arm with layer thirds, repeat known conditions on known scenes; the new conditions
  are `null` and `open_*` (T1), the harm arm with layer subsets (T2), and all of T3.
- Smoke tests before scored runs may print identities and timing only.

## Results
_(to be filled after the runs)_

## Addendum (2026-12-22 12:30 IST, written before any T2 or T3 run; nothing above is changed)

Disclosure. The T1 smoke test (dev scene 2000, outside the scored seeds) printed, besides identities and timing,
the null-configuration order asymmetry (max 1.9e-5 over captions and arms), i.e. the T1.0 premise check on one
unscored scene.

T2, fixed details. O = image A of the next scene in the list, `ids[(k + 1) % 30]` as in E011/E012 (2129 takes 2100).
Decoder layers n = 24: rw_early = 0-7, rw_mid = 8-15, rw_late = 16-23, rw_rest = 8-23 (only DeltaNet layers are
changed; attention caches are never touched); rw = all layers through the E012 code path (`layers=None`). R6 =
caption/answer tokens cannot attend to the first block, `cap_cols=(C0, lq)` as in E012. alone = `Probe.single` on T
with the pair wording. rho is a ratio of means; CIs from `metrics.boot` (5000, seed 2027), paired over scenes. A
version (no-mask, R6) is informative iff the CI of mean(H_alone - H_usual) (resp. H_usual_R6) excludes 0.
layer-decoupled may use either informative version; shared is evaluated within one informative version (no-mask
first); if both readings hold, the reading is mixed. Identities: rewinding an empty layer set equals usual, rewinding
all 24 layers by set equals rw (both exact).

T3, fixed details. Images: A and B of dev scenes 2100-2129 and one blank (61 images), each encoded alone; the
prefix [0, 3) is run, then the block [3, 69) with a recorder around transformers' `torch_chunk_gated_delta_rule`
(identity: the recorded final state equals the cache's state). T3.a error per head = ||S_rec - S_model||_F /
||S_model||_F, max over images, layers and heads. T3.b: S = the prefix state, S' = the blank's end state of the same
layer; F, F' = the model's own kernel (float32, MPS) on the recorded inputs from S and S' (a layer's kernel inputs do
not depend on its recurrent state); error per (image, layer) = ||(F - F') - Phi(S - S')||_F / ||Phi(S - S')||_F over
the layer's heads, Phi in float64; criterion: max <= 1e-4 (also logged: the same numerator over ||F||_F). T3.c: rank =
numpy `matrix_rank` (float64, default tolerance) of the block's l2-normalised keys per head; Gamma = exp(sum g);
deviation on the complement = ||(Phi - Gamma I) P_perp||_2 / Gamma; the inherited offset is the first image's mark
Delta_A carried through its twin B's block. T3.d: Delta = end state minus prefix state, flattened over the heads of
a layer; sharedness = mean cosine over image pairs from different scenes (A and B of every scene; same-scene pairs
excluded); effective rank = exp(entropy of the normalised singular values) per head, mean over heads. The two
predictions are judged on means: sharedness over DeltaNet layers {0,1,2,4,5,6} vs {16,17,18,20,21,22}; blank vs
mean scene effective rank over all 18 DeltaNet layers.

## T1b The full channel factorial (pre-registered 2026-12-22 17:29 IST, after T1's results, before any T1b run)

Why. T1.1 failed: with only the inherited-state channel open, recall H = 0.37 [0.22, 0.53], 11% of usual (3.43);
yet closing that channel alone (rw) removes the effect (-0.14). The order signal is therefore a conjunction of
channels. T1b runs all 2^4 = 16 open sets T of {y = yst, a = att, z = zst, p = pos} (T1's seven included) on the same
scenes, arms and code (`t1_symmetry.configs`), and decomposes H over channels exactly.

Statistics (fixed now). Per arm and open set: mean H with 95% bootstrap CI (`metrics.boot`, 5000, seed 2027). Harsanyi
dividends m(T) = sum over S subset of T of (-1)^{|T|-|S|} H(S) (per scene, then mean with CI); Shapley values
phi_i = sum over T containing i of m(T)/|T| (they sum to H(all) - H(none)); leave-one-out drops
H(all) - H(all minus i); minimal sufficient sets = smallest T with mean H_recall(T) >= 0.5 H_recall(all) and CI
lower > 0. Lean: the Mobius inversion and Shapley efficiency used here are proved in `Channels.lean` (to be added; the
analysis does not depend on it).

Predictions:
- **T1b.0 determinism.** The seven configurations of T1 reproduce T1 (every score within 1e-4).
- **T1b.1 no order without the inherited state.** recall: every T not containing y has |mean H(T)| <= 0.25 H(all).
- **T1b.2 (the author's guess, low confidence).** The minimal sufficient set is {y, z}: H_recall({y,z}) >= 0.5 H(all)
  with CI lower > 0, while H_recall({y,a}) and H_recall({y,p}) are each < 0.5 H(all).
- **T1b.3 wording-blind selection.** Whatever opens the order, the 0.8B selects the same block whether it is asked
  about the first or the last image: for every T with |mean H_recall(T)| >= 0.5, mean H_pair(T) has the opposite sign,
  and across the 16 sets corr(mean H_recall, mean H_pair) <= -0.9.

## Addendum 3 (2026-12-22 17:37 IST, before any T1b run and before any T3 output)

Compute moves to Kaggle. At 17:35 IST the user instructed (in another session; recorded in the project memory) that
no experiment runs on the laptop. T1 (12:25) and T2 (17:20-17:30) had already run on this Mac's GPU as registered.
T3 had been started locally at 17:33; it was stopped at image 48/61, before writing any output (its log is
results/T3/run.log; an earlier local attempt crashed on a float64-on-MPS bug in the T3.b code, also before any output,
results/T3/run_crash1.log; after the fix the full code path was run once on unscored dev scene 2000 and only its exit
status was read). T3 and T1b now run on a Kaggle T4 (CUDA, float32), same scripts, scenes and thresholds, in one
private kernel launched by kaggle/launch.py, which ships `git archive HEAD` of code/ plus these scripts verbatim
(sha256 recorded in each summary).

Amendment of T1b.0 forced by the device change: T1 ran on MPS, T1b runs on CUDA, so per-score agreement within 1e-4
is not a meaningful determinism check. T1b.0 becomes: for each of T1's seven configurations and both arms, |mean H
(T1b) - mean H (T1)| <= 0.05 (the code-path tolerance used for E015); the max per-score difference is logged.
T1b.1-T1b.3 are unchanged; T1b's tables use the Kaggle scores for all 16 sets.
