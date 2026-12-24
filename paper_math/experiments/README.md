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
(Filled after the runs; read from results/T*/; scripts t1_rules.py and t2_layers.py's `rules`.)

**T1** (MPS, run 12:25-12:31, `results/T1/t1_summary.json`, `t1_rules.json`). Identities exact (0.0); code path vs
E015 max |diff of mean H| 6.1e-6.
- T1.0 exact null: **held**. Max order asymmetry 3.1e-5 (recall 2.5e-5, pair 3.1e-5); max |H|, |A| 2.2e-5.
- T1.1 inherited state carries order: **failed**. Recall H(open_yst) 0.37 [0.22, 0.53] vs usual 3.43 (ratio 0.11).
- T1.2 other channels carry little: **held**. open_pos 0.06, open_att -0.02, open_zst -0.20 (ratios <= 0.06).
- T1.3 pair H(open_yst) < 0: **held**. -0.26 [-0.35, -0.18].
- Logged: rw recall -0.14 [-0.31, 0.03]; pair usual -2.32, pair rw 0.23. By the Mobius identity, dividends of order
  >= 2 sum to 3.22 (94% of usual): order is carried by interactions of channels. Led to T1b (registered 17:29).

**T2** (MPS, run 17:28-17:33, `results/T2/t2_summary.json`, `rules`). Identities exact (0.0).
- Harm H_alone - H_usual = 2.17 [1.54, 2.85]; with R6 2.57 [1.93, 3.27]: both versions informative.
- rho: rw 1.05, rw_early 1.04 [0.84, 1.30], rw_mid -0.02, rw_late 0.13, rw_rest 0.09 (R6: 0.92, 0.92, 0.02, 0.07,
  0.08). Separation cost: rw and rw_early 0.83 [0.70, 0.97]; mid, late, rest 0.00.
- **Reading: shared** (in both versions). The harm and the separation live in the same DeltaNet layers (0-7).

**T1b** (Kaggle T4, CUDA float32, kernel `ab-math-t3-t1b`, 11.8 s/scene, `results/T1b/t1b_summary.json`; scripts'
sha256 equal the local files). Efficiency identity exact (8.9e-16).
- T1b.0 determinism (as amended in Addendum 3): **held**. Max |mean H(T1b) - mean H(T1)| over the 7 configurations and
  both arms 2.4e-5 (<= 0.05). The original per-score criterion (1e-4) would have failed: max per-score difference
  4.5e-4, MPS vs CUDA; the script's built-in rule still prints the original criterion (`"pass": false`).
- T1b.1 no order without y: **held**. Max |mean H_recall(T)| over T without y 0.40 (az) <= 0.86 = 0.25 H(all).
- T1b.2 minimal sufficient set {y, z}: **held**. H_recall({y,z}) 3.46 [2.68, 4.28]; {y,a} 0.44 [0.26, 0.62]; {y,p}
  0.44 [0.26, 0.62]. The only minimal sufficient set is {y, z}.
- T1b.3 wording-blind: **held**. corr(H_recall, H_pair) over the 16 sets -0.997; no sign violations.
- Logged: dividend m({y,z}) recall 3.29 [2.55, 4.10] (96% of H(all) = 3.43), pair -2.08 [-2.66, -1.53]. Shapley,
  recall: y 2.02 [1.58, 2.46], z 1.39 [1.10, 1.70], p 0.20 [0.14, 0.25], a -0.17 [-0.28, -0.08]. Leave-one-out
  drops, recall: y 3.57, z 2.93, p 0.39, a -0.48. Reading: order reaches the answer through the conjunction of the two
  recurrent links (the second image's inherited state and the question's inherited state); attention and positions
  add little, and the attention channel slightly opposes.

**T3** (Kaggle T4, CUDA float32, same kernel, 371 s, `results/T3/t3_summary.json`; fla not installed, so the torch
kernel ran). Identities exact: recorded final state = cache state (0.0), prefix state shared (0.0); 66-token block.
- T3.a recurrence = implementation: **held**. Max relative error 1.8e-6 (<= 1e-4).
- T3.b affine response: **held**. Max relative error 2.2e-6 (relative to F: 2.8e-7); median 9.5e-7.
- T3.c untouched directions: **held**. Key rank 66 in every head of every image (17,568 heads), so 62 untouched
  directions; ||(Phi - Gamma I) P_perp|| / Gamma <= 3.1e-15. Logged: total decay Gamma varies by layer from ~1 (median
  0.88 in layer 0) to ~0 (median 9e-20 in layer 1). An inherited offset lies mostly on the block's key span (3-8% of
  its energy on the complement); the complement keeps 10-53% of its energy per layer vs 3-12% on the span, so after
  the block 6-16% of what survives lies on the complement.
- T3.d where the mark lives: both predictions **held as registered, the first only nominally**. Sharedness, early
  DeltaNet layers 0.873 vs late 0.864 (difference 0.009, smaller than the spread across layers, 0.78-0.97). Blank
  effective rank 6.85 < scene 7.94, but far from the near rank-one mark the rationale expected. Logged: Delta of
  different scenes has cosine 0.78-0.97 per layer and Delta of a scene vs the blank 0.63-0.95: most of an image's mark
  on the state is common to every image, including a blank.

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

Correction note (17:44 IST): Addendum 3 gives T2 as 17:20-17:30; from the file times it ran 17:28:23-17:32:48, i.e.
still before the 17:35 instruction. Nothing else changes.

## R battery (registered 2026-12-22 22:42 IST, in response to two external reviews; before any R run, smoke test included)

Why. Both reviews ask what the {y,z} interaction is made of, whether it depends on the metric, whether closing z just
breaks the model, whether the donor theorem holds in its own regime, and whether T1b replicates on held-out scenes,
another prompt and 4B. Script r_battery.py (cells defined in its docstring), rules r_rules.py (this section in code).

Runs. Test seeds 3600-3699 (n = 100). Qwen3.5-0.8B float32 with all cells, Qwen3.5-4B float16 with the "core" cells
(no swap_a, swap_full, sw_other). Prompts W1 (as T1) and W3 (a new paraphrase, KEY cells only). Kaggle T4.
Statistics as T1b: 95% paired bootstrap over scenes (5000, seed 2027), no correction for multiple tests. Metrics: H,
strict accuracy, and Hnorm = H / (|H| + |A| + |B|) per scene. "Usual" below is the same arm's usual cell.

R0 validity. m_1111 = usual and m_0000 = rw (<= 1e-4 float32, 1e-3 float16), replayed kernel = recorded state
(relative 1e-4 / 1e-2), all scores finite. Base effect: recall W1 strict(usual) >= 0.70 and strict(rw) <= 0.20; if it
fails at a size, that size is reported but not read.

Predictions (recall arm unless stated; confidence in brackets, 4B always low):
- **R1 competence.** Single image: c = H(alone_z) / H(alone); order: o = H(o_yap) / H(usual). Reading "specific" if
  c >= 0.5 and the interval of c - o is above 0, "general" if c <= 0.25, else "partial". Prediction: specific (low).
  "general" would mean that closing z breaks binding as such, and the {y,z} reading would have to be withdrawn.
- **R2.1 donor theorem in its own regime (a check, 0.8B).** swap_full = sw_other_full_rev, score by score, <= 1e-4.
- **R2.2 the swap needs z too.** |H(swap_z)| <= 0.25 |H(swap)| (medium).
- **R2.3 (0.8B, no prediction).** How the mark on the first image is read in the swap: "direct" if
  H(swap_a) / H(swap) >= 0.5, "via Q" if <= 0.25, else "partial".
- **R3.1 pass-through is not the carrier.** |H(m_0010)| <= 0.25 H(usual) (medium).
- **R3.2 the encoding of the second image is.** H(m_1101) >= 0.5 H(usual), interval above 0 (medium).
- **R3.3 (guess, low).** The attention KV entries alone suffice: H(m_1000) >= 0.5 H(usual). If instead m_0111 does and
  m_1000 does not, the mark is read from the recurrent state.
  Logged: all 16 cells, dividends and Shapley shares over K, W, T, C in three metrics; z_M, z_C.
- **R4.1 no order without y.** For none, o_z, o_ap, rw: |H| <= 0.25 H(usual) and strict <= 0.20 (high at 0.8B).
- **R4.2 synergy.** The y-z interaction in H has its interval above 0 both with a, p closed and with a, p open, and
  H(o_yz) >= 0.5 H(usual), interval above 0 (high at 0.8B).
- **R4.3 metric.** Synergy also in strict accuracy: strict(o_yz) - strict(o_y) has its interval above 0. Metric gap:
  y alone gives >= 0.25 of usual strict but <= 0.25 of usual H (high at 0.8B, since T1b showed both).
- **R4.4 preference or selection.** bias = (H_recall - H_pair)/2, sensitivity = (H_recall + H_pair)/2 on usual. At
  0.8B bias > sensitivity, at 4B sensitivity > bias (interval of the difference excludes 0).
R4 is judged separately for W1 and W3. R4 at W1 on 0.8B is the replication; everything else is new.

What follows. If R4.1 and R4.2 hold on held-out scenes, the paper keeps "order needs both recurrent links" as an ordinal
claim and drops percentages as headline numbers. If they fail at 4B, the claim is restricted to 0.8B.

Disclosure. Known when written: all T and E results so far, the post hoc analysis in results/posthoc (strict and Hnorm
for T1b, bias and sensitivity), and E012 on these same test scenes (usual, rw, sw_other in W1, both sizes: strict 0.87
usual and 0.04 rw at 0.8B). E018 (the swap on these scenes, another session) has no results yet. No mediator, z_M, z_C,
alone_z, swap_z, swap_a, swap_full or W3 score has been seen on any scene. r_rules.py was tested on synthetic scores
only. The E015 predictions listed elsewhere in this project were written during that run, not before it.
Smoke test: dev scenes 2000-2001 at 0.8B and 2000-2001 at 4B, printing identities, finiteness and timing only.

R addendum (22:42 IST, before the main R run). R4.4 is a check, not a prediction: E012's published H on these
scenes already fixes it (0.8B usual recall 3.64, pair -2.47; 4B usual recall 12.86, pair 7.90), in W1 at both sizes.
Only its W3 version is new.

## R5 repair (registered 2026-12-22 22:49 IST, before any R5 run; script r_repair.py, rules in its `rules`)

Why. T2 tested five coarse layer groups and measured no gradient, so it neither tests the first-order theorem nor rules
out a finer repair. R5 tests edits theta in [0,1]^306 of the second image's inherited state (one number per DeltaNet head
for the matrix, one per layer for the conv buffer; 0 = usual, 1 = rewind). Qwen3.5-0.8B float32 only: 4B shows no harm.
Fit on dev 2100-2149, judged on test 3600-3699, wording W1, Kaggle T4.

- **Validity.** theta = 0 and 1 reproduce the T2 code path (<= 1e-3, different route), autograd agrees with finite
  differences (relative 5%), and the harm on test has its interval above 0. Otherwise not read.
- **R5.1 first order (no prediction).** Cosine of the mean gradients of H_harm and H_sep, the certificate of
  Repair.lean, and the cross-fitted first-order effect of the LP direction. With 306 free numbers a direction almost
  always exists in sample, so only the cross-fitted effect and R5.3 are read.
- **R5.2 finer resets.** An edit is a repair if rho >= 0.5 (lower end >= 0.25) and strict separation cost <= 0.10 (upper
  end <= 0.20), T2's thresholds. Prediction: none of the 6 single early layers and 6 leave-one-out sets is one (medium).
- **R5.3 the strongest edit we can fit.** Prediction: neither the LP edit (t = 0.25, 0.5, 1) nor the fitted edit is a
  repair (low). Reason: if the harm is itself the preference for the unmarked image, harm and separation are one effect.
- If an edit is a repair, the "a reset is not a repair" claim is limited to layer resets and the edit is reported as a
  positive result, with its strict accuracy on last-image questions (pair arm). If none is, the paper may say only that
  no edit in this family, fitted this way, was a repair.
Sixteen edits are judged with no correction for multiple tests. Smoke test: dev 2000-2001, checks and timing only.

### R5 addendum 1 (written 2026-12-22 23:29 IST, after the first R5 smoke test, before any R5 result)

The first smoke test (dev 2000-2001) failed one validity check: autograd against finite differences was 0.9% for harm and
6.1% for separation, above the registered 5%. Path checks passed (<= 2.7e-5). No score was printed or read, and the
repair run was not launched. That estimate used one-sided steps of 0.02 and 0.04 in all 306 coordinates at once, so its
own truncation error may be the cause. This is a guess until tested.

The limit stays at 5%. The estimator is replaced, fixed here before it is run: central differences at steps 0.04, 0.02,
0.01, 0.005, extrapolated from the last two, (4 D(0.005) - D(0.01)) / 3, along two directions (all ones, and a fixed
random direction in [0,1]^306, seed 7), for both arms, on the first two scenes. All eight must be within 5%. The error at
each step is printed: if the gradient is right it should shrink with the step. If any of the eight fails, the gradient is
treated as wrong and R5 is not launched. The full run repeats the check on its own first two dev scenes and stores
`checks.ok`; if it is false, R5 is not read. Edits, thresholds and predictions are unchanged.

**Outcome of addendum 1 (smoke test 2, 2026-12-23 00:03 IST; checks only, no score read).** All eight comparisons are
within 5%, path checks <= 3.1e-5. In the comparison that had failed (separation, all ones, scene 2000) the central-
difference error falls 12.2%, 3.5%, 0.8%, 0.14% over the four steps, so the first estimate's truncation error explains the
failure. Seven of the eight extrapolated errors are below 0.8%. The eighth (harm, random direction, scene 2001) is 3.8%
and does not shrink with the step (2.7%, 1.5%, 2.0%, 2.4%), unlike the all-ones direction on the same scene (0.1%). It
passes the rule. A small derivative in that direction would explain it, but the smoke log does not print its size. The
full run stores it. Repair run launched after this note.

## R battery results (written 2026-12-23 01:08 IST; kernel ab-math-r-main, test 3600-3699, n = 100)

Files: results/R08, results/R4 (r_summary.json, r_rules.json, kaggle_run.log). Script hash equals the registered one.
Validity R0 holds at both sizes: identities 0.0, donor mirror 1.7e-5, all finite. Base effect passes (0.8B strict 0.83
usual, 0.06 rw; 4B 1.00 and 0.03). NaN entries in r_rules.json are 0/0 ratios in the logged pair-arm table only.

| Rule | 0.8B | 4B |
|---|---|---|
| R1 competence, H(alone_z)/H(alone) | 0.10 [0.09, 0.12], **general** (predicted specific) | 0.54 [0.52, 0.57], specific, gap 0.10 [0.08, 0.12] |
| R2.1 donor mirror (check) | pass, 1.7e-5 | not run |
| R2.2 swap needs z | pass, 0.12 | **fail**, 0.36 |
| R2.3 H(swap_a)/H(swap) | 0.98, "direct" | not run |
| R3.1 pass-through alone small | pass, -0.04 of usual | pass, -0.07 |
| R3.2 encoding (K, W, C) | pass, 0.86 [0.82, 0.90] | pass, 0.87 [0.85, 0.88] |
| R3.3 K alone suffices (guess) | pass, 1.13 [1.07, 1.19] | pass, 0.82 [0.80, 0.85] |
| state alone, m_0111 (logged) | -0.01 [-0.04, 0.02] | -0.09 [-0.11, -0.07] |
| R4.1 no order without y, W1 | **fail**: o_ap strict 0.23 > 0.20 (H within limit) | **fail**: o_ap strict 0.51 (H 0.83, within limit) |
| R4.1, W3 | pass | **fail**: o_ap strict 0.28 (H within limit) |
| R4.2 synergy in H, W1 / W3 | pass 0.99 / pass 0.83 | pass 0.85 / pass 0.75 |
| R4.3 synergy in strict, W1 / W3 | pass 0.26 / pass 0.15 | **fail** 0.00 / **fail** 0.00 (y alone 1.00 and 0.99) |
| R4.3 metric gap, W1 / W3 | pass / pass | **fail** / **fail** (y alone 0.32 and 0.26 of H) |
| R4.4 bias against sensitivity, W1 / W3 | bias larger / bias larger | sensitivity larger / sensitivity larger |

Consequences fixed in advance.
- R1 is "general" at 0.8B: closing z cuts the single-image contrast to 10%, more than it cuts the order contrast (19%).
  The {y,z} conjunction reading is **withdrawn at 0.8B**. The y-z interaction in H is what a gain on all contrasts gives.
- The ordinal claim "order needs both recurrent links" required R4.1 and R4.2. R4.1 fails, so that claim is dropped at
  both sizes, not only restricted to 0.8B. At 4B y alone already gives strict 1.00. Percentages are not headline numbers.
What holds. Without y the contrast is at most 8% of usual in absolute value (both sizes, both wordings), but at 4B it
still decides 51% (W1) and 28% (W3) of scenes strictly, so y carries nearly all of the contrast and is not strictly
necessary. For first-image questions the order signal is in the attention key-value entries of the second image's block
(K alone suffices), and the recurrent state handed to the question carries none of it alone.

**Post hoc** (posthoc_r.py, results/posthoc/r_posthoc.json; not registered, seen after the scores).
- Order contrast over single-image contrast, z in the same condition: 0.8B 0.62 [0.58, 0.66] open, 1.14 [1.01, 1.27]
  closed; 4B 1.63 [1.58, 1.69] open, 1.34 [1.30, 1.37] closed. Relative to what the model can do on one image, closing z
  does not remove order.
- At 4B the last-image question needs more than y. Its strict accuracy is 0.93 usual, 0.00 with z closed (o_yap), 0.06
  with a, p closed (o_yz), 0.17 with K alone. Sensitivity to the wording: usual 10.34, o_yz 4.15, o_yap 1.65, o_y 0.65.
  With z closed the 4B gives the first-image answer to both questions. So z and a/p matter for selecting by wording, a
  different role from carrying the mark. a and p were not separated, so which of them is needed is unknown.
- In the swap, the mark sits on the first image, a is closed in swap_a and the question inherits from the second image,
  so the mark can only be read from the first image's attention entries. Together with K alone sufficing, this answers
  the reviewer's question on how the swap works: the image that inherited a state is written differently into attention
  memory, and the question reads that.

## R5 results (written 2026-12-23 02:09 IST; kernel ab-math-r5-repair, results/R5)

Valid: all eight gradient checks within 5% (max 1.3%), path checks <= 2.7e-5, harm on test 1.94 [1.59, 2.30]. The script
hash equals the local file.
- **R5.1.** Cosine of the mean gradients of harm and separation 0.09. No first-order certificate against a repair exists
  (max violation 0.28). Cross-fitted first-order effect of the LP direction: harm +4.01 [3.18, 4.85], separation +0.75
  [0.44, 1.07].
- **R5.2 held.** None of the 6 single layers and 6 leave-one-out sets is a repair. Layer 0 alone is closest: rho 0.76
  [0.64, 0.91], cost 0.15 [0.07, 0.23].
- **R5.3 failed: repairs exist.** Fitted edit rho 1.23 [1.03, 1.50], cost 0.04 [-0.01, 0.09]. LP edit at t = 0.25 rho
  0.58 [0.47, 0.72], cost 0.03 [0.00, 0.07]; at t = 0.5 rho 1.19 [0.97, 1.49], cost 0.08 [0.03, 0.14]. LP at t = 1 is not
  (cost 0.33). As fixed in advance, "a reset is not a repair" is limited to layer resets.
- **Limits of the result, not in the rule.** Strict accuracy in the harm arm rises only from 0.69 to 0.79 with the fitted
  edit (0.90 for the image alone, 0.89 with a full rewind). Yes/no answer accuracy rises 0.733 to 0.765 in the harm arm and
  **falls** 0.777 to 0.677 in the separation arm. Last-image questions with a twin stay at strict 0.00. No control edit
  was run, so R5 does not show that the fitted pattern matters more than its strength. S tests that.

## S battery (registered 2026-12-23 02:09 IST, before any S run, smoke test included)

Why. After R, the open points are: the full factorial exists on 30 dev scenes only; the last-image analysis at 4B is post
hoc; the attention-memory result has two sizes, no layers, no split into keys and values, and no real photos; and the R5
edits have no controls. Script s_battery.py (cells in its docstring), rules s_rules.py (this section in code), frozen edits
s_theta.json (from R5). Kaggle T4. Statistics as R. No correction for multiple tests.

Runs.
| Run | Model | Data | n |
|---|---|---|---|
| S-factorial | 0.8B float32, 4B float16 | test 3700-3799 | 100 |
| S-localise | 0.8B float32, 2B float32, 4B float16 | test 3700-3799 | 100 |
| R battery, core cells (r_battery.py, r_rules.py unchanged) | 2B float32 | test 3600-3699 | 100 |
| S-natural | 0.8B float32, 4B float16 | NaturalBench yes/no test, first 200 items | 200 |
| S-repair | 0.8B float32 | test 3700-3899 | 200 |

frac_X = (H_X - H_rw) / (H_usual - H_rw) in the recall arm. "Repair" is T2's rule: rho >= 0.5 (lower >= 0.25), strict
separation cost <= 0.10 (upper <= 0.20).

Predictions (confidence in brackets).
- **F1** every set without y has |H| <= 0.25 of all-open, recall, both sizes (high). **F2** H is ordered in three tiers: no y
  < y without z < y with z (high). **F3** the {y,z} dividend is the largest in H (0.8B high, 4B medium). F1-F3 say nothing
  on whether z is specific to order; R1 answered that.
- **F4** (4B, replicates a post hoc finding) last-image strict accuracy is >= 0.80 with all open, <= 0.20 with z closed and
  <= 0.20 with a, p closed (high). **F5** (4B) which of a, p is needed. a is a check: E007 found strict 0.00 at 4B when the
  second image cannot attend to the first. Whether p is needed: no prediction.
- **L1** K alone has frac >= 0.5 and the states alone (S) <= 0.25: 2B (medium), 0.8B and 4B (high, replicates R3).
- **L2** keys or values: no prediction. For text content, Liang et al. (2612.23920) find the values. A reading of "keys"
  would mean that order identity is stored differently from content.
- **L3** the best single attention layer, chosen on even scenes, has frac >= 0.5 on odd scenes: no prediction.
- **L4** where harm is measurable, taking only Q's key-value entries from the rewound pass (S) recovers rho >= 0.5
  (medium). **L5** any of Kk, Kv, uKk, uKv is a repair at read time: no prediction. Four cells are judged.
- **N1** on real photos K alone has frac >= 0.5, S <= 0.25 and pairing(K) >= pairing(usual) - 0.15 (medium).
- **P1** the fitted edit is a repair on fresh scenes in W1 (medium-high) and W3, a wording it was not fitted on (low).
- **P2** it raises strict accuracy in the harm arm, interval above 0 (medium).
- **P3** it beats all five uniform or layer-mean controls and the mean of three head shuffles in strict(harm) +
  strict(separation), each interval above 0 (low). **P4** no uniform reset (0.25, 0.5, 0.75, the fit's mean) is a repair
  (low).

What follows. If P1 fails in W1, the repair is reported as not replicated. If P1 holds but P3 fails or P4 fails, the paper
says a partial reset of that strength is enough and makes no claim about heads. If L2 is not "keys" or "values", no
localisation to one of them is claimed. A size where the base effect or the harm is not readable is reported and not read.
Answer accuracy is reported next to every repair claim.

Disclosure. Known when written: everything above, E012 (usual, rw and the unrelated state on test 3600-3899 at 0.8B and
4B, aggregates), E007 at both sizes (4B: no harm from an unrelated scene, last-image strict 0.90), and E016 at 0.8B on 500
NaturalBench test items (recall pairing 0.91 usual, 0.17 rewound, 0.91 with another photo's state). E018 has not run. No
key-only, value-only, per-layer, per-token or control-edit score has been seen on any scene, and no 2B score. s_rules.py was
tested on synthetic scores only. Smoke test: dev scenes 2000-2001 (dev items for photos), identities and timing only.

### S addendum 1 (written 2026-12-23 03:45 IST, before the S main run; the smoke test was running, no score read)

A single-arm score cannot tell following the word "first" from preferring the first image. Sensitivity
(H_recall + H_pair) / 2 can (E019 of the companion project uses the same measure). Post hoc on R (seen before this was
written): sensitivity as a share of usual is at most 0.035 in absolute value in all of {none, z, ap, azp} at 0.8B and 4B in
both wordings, including the 4B set {a, p} whose strict first-image accuracy of 0.51 failed R4.1. New rules, on the
fresh scenes 3700-3799 and the photos:
- **F6** for each of the 8 sets without y, |sensitivity| <= 0.10 of all-open, interval inside [-0.15, 0.15], both sizes
  (high). Sets {a}, {p}, {a,z}, {z,p} have not been seen in this measure on held-out scenes. This does not undo the
  failure of R4.1, which used another measure.
- **F7** the shares of the 8 sets with y are reported, no prediction for {y,z,a} and {y,z,p}. Known from R at 4B: {y}
  0.06, {y,z} 0.40, {y,a,p} 0.16.
- **L6** the states alone (S) give |sensitivity| <= 0.10 of usual, interval inside [-0.15, 0.15], at 2B and on photos
  (medium-high), 0.8B and 4B (high, seen in R). Shares of K, keys and values are reported, with L2's reading rule.
A size is read only if its usual sensitivity has its interval above 0.

### S addendum 2 (written 2026-12-23 03:51 IST, after the smoke test and before the S main run; no score read)

Smoke test (kernel ab-math-s-smoke, dev items only): all nine jobs exited 0, every score finite, every identity 0.0, 20 to
36 s per item. The factorial mode has no identity of its own, so three are fixed here and read after the main run, before
any F rule. On the shared scenes 3700-3799, entry by entry: c_1111 (factorial) = usual (localise) and c_0111 = rw, each
within 1e-4 at 0.8B and 1e-3 at 4B (the limits of the localise mode); and |H| of c_0000 at most 1e-3 per scene at 0.8B and
0.10 at 4B (the limit of R's routing identity in float16). If one fails, F1-F7 are not read at that size until the cause is
known. The only change to the launcher is that R2 moved to the second GPU's queue, to balance the two queues. No cell, scene, rule or
threshold changed.

## S battery results (written 2026-12-23 11:36 IST; kernel ab-math-s-main, results/S)

Validity. All nine jobs exited 0, scripts shipped = scripts registered (sha256), all scores finite, every identity 0.0.
Addendum 2 checks: c_1111 = usual and c_0111 = rw entry by entry (difference 0, both sizes, both arms); all channels
closed: max |H| 8.6e-6 at 0.8B and 0.023 at 4B (float16), so the exact null now also holds at 4B and on test scenes.
Intervals: 95% paired bootstrap over scenes, no correction for multiple tests.

**Factorial (test 3700-3799, n = 100).**
| Rule | 0.8B | 4B |
|---|---|---|
| F1 no first-image contrast without y | pass, max abs H 0.49 of 3.42 | pass, 1.17 of 12.62 |
| F2 three tiers | pass: up to 0.10 / 0.52-0.67 / 3.01-3.97 | pass: up to 0.90 / 4.00-5.53 / 10.65-12.62 |
| F3 {y,z} the largest dividend in H | pass, 0.93 of the total | pass, 0.54 |
| F4 last-image strict needs z, and a or p | not readable (usual 0.01) | pass: 0.87 usual, 0.00 z closed, 0.05 a and p closed |
| F5 which of a, p | not readable | attention only: 0.91 with p closed, 0.00 with a closed |
| F6 no sensitivity without y (8 sets) | pass, largest share -0.07 [-0.11, -0.02] | pass, largest -0.02 [-0.03, -0.01] |
In strict accuracy the largest recall dividend is y alone (0.64 at 0.8B, 1.00 at 4B), not {y,z} (0.22, -0.01): the metric
dependence seen in T1b holds on test scenes at both sizes. F7, share of usual sensitivity after closing one channel (0.8B / 4B):
y -0.04 / -0.02, a 0.97 / 0.28, z 0.24 / 0.16, p 1.03 / 0.98. R1 still applies to z: closing it also hurts one image alone.

**Localisation.** Share of the usual-minus-rewound first-image contrast (frac), and share of usual sensitivity (sens).
| Run | n | K frac | S frac | keys frac | values frac | K sens | S sens | keys sens | values sens |
|---|---|---|---|---|---|---|---|---|---|
| 0.8B scenes | 100 | 1.13 [1.07, 1.18] | 0.05 [0.03, 0.07] | 1.28 [1.22, 1.34] | 0.28 [0.24, 0.32] | 0.61 [0.52, 0.68] | -0.04 [-0.11, 0.01] | 0.18 [0.12, 0.24] | 0.22 [0.13, 0.31] |
| 2B scenes | 100 | 1.20 [1.16, 1.23] | 0.04 [0.03, 0.05] | 0.81 [0.77, 0.87] | 0.38 [0.34, 0.42] | 0.80 [0.76, 0.84] | -0.02 [-0.03, -0.01] | 0.20 [0.18, 0.23] | 0.13 [0.11, 0.15] |
| 4B scenes | 100 | 0.83 [0.80, 0.85] | -0.02 [-0.03, -0.02] | 0.41 [0.39, 0.43] | 0.19 [0.17, 0.21] | 0.47 [0.45, 0.48] | -0.02 [-0.03, -0.01] | 0.03 [0.02, 0.03] | 0.03 [0.02, 0.04] |
| 0.8B photos | 200 | 0.83 [0.81, 0.86] | 0.21 [0.19, 0.24] | 0.45 [0.42, 0.48] | 0.16 [0.14, 0.18] | 0.67 [0.65, 0.69] | 0.03 [0.02, 0.03] | 0.12 [0.11, 0.13] | 0.05 [0.04, 0.06] |
| 4B photos | 200 | 0.54 [0.52, 0.57] | 0.05 [0.05, 0.06] | 0.12 [0.11, 0.13] | 0.07 [0.06, 0.08] | 0.38 [0.37, 0.40] | 0.01 [0.00, 0.01] | 0.02 [0.02, 0.02] | 0.01 [0.01, 0.01] |
- **L1** pass at 0.8B, 2B, 4B. **N1** pass at both sizes (pairing with K alone 0.86 against 0.91, and 0.97 against 0.99).
- **L2** for the contrast, into the rewound pass: mixed at every scene size (keys carry more than values), mixed on photos at
  0.8B, both needed on photos at 4B. No localisation to keys or to values is claimed.
- **L3** localised to one attention layer at 0.8B (layer 7, odd scenes 1.07 [0.98, 1.16]) and 2B (layer 7, 0.77 [0.69,
  0.85]), not at 4B (best layer 11, 0.36 [0.33, 0.39]). In sensitivity layer 7 alone gives 0.32 and 0.29.
- **L4** pass at 0.8B (rho 1.02 [0.87, 1.20]). FAILS at 2B (-0.29 [-0.45, -0.17]), where harm is readable (2.31 [1.99, 2.62])
  but the full rewind itself recovers only 0.40 [0.33, 0.47]. 4B: no harm to read.
- **L5** no read-time repair at 0.8B or 2B among Kk, Kv, uKk, uKv.
- **L6** pass in all five runs. Reading for keys against values: both needed in all five.
What this supports: without the second image's attention entries from the usual pass the order words have no effect, whatever
states the question receives. With those entries alone the first-image contrast returns, but only 38 to 80% of the
sensitivity. Keys or values alone return at most 22% of it. So K is needed, and it is not sufficient for "first" and "last".

**2B, R battery core cells (test 3600-3699, n = 100, r_rules.py unchanged).** R1 "general" (one image alone keeps 0.17 of H
with z closed, order keeps 0.23). R2.2, R3.1, R3.2, R4.1, R4.2 and R4.3 pass, both wordings where they apply. K alone 1.25
[1.21, 1.30], states alone -0.03 [-0.05, -0.01]. Last-image strict 0.13: like 0.8B, 2B mostly prefers the first image.

**Repair (0.8B, test 3700-3899, n = 200; harm 1.99 [1.73, 2.26]; frozen edits of R5).**
| Edit (W1) | rho | strict cost | strict harm arm | yes/no separation arm | repair |
|---|---|---|---|---|---|
| none | | | 0.74 | 0.79 | |
| full rewind | 1.16 [1.06, 1.26] | 0.87 [0.82, 0.92] | 0.92 | 0.49 | no |
| fit | 1.26 [1.11, 1.44] | 0.02 [-0.01, 0.06] | 0.86 | 0.68 | yes |
| LP 0.25 / 0.50 | 0.56 / 1.17 | 0.04 / 0.08 | 0.76 / 0.82 | 0.78 / 0.74 | yes / yes |
| uniform 0.25 / 0.50 / 0.75 / fit's mean | 0.06 / 1.06 / 1.29 / 1.01 | 0.04 / 0.28 / 0.71 / 0.26 | 0.77 / 0.88 / 0.90 / 0.86 | 0.72 / 0.57 / 0.52 / 0.59 | no, all four |
| fit's layer means | 0.53 [0.46, 0.60] | 0.09 [0.05, 0.12] | 0.84 | 0.68 | yes |
| head shuffles A / B / C | 0.73 / 1.26 / 0.90 | 0.04 / 0.20 / 0.22 | 0.81 / 0.88 / 0.88 | 0.71 / 0.62 / 0.60 | yes / no / no |
- **P1** pass in W1 (replicates R5 on 200 new scenes). FAILS in W3: rho 0.38 [0.35, 0.41], cost 0.04 [0.01, 0.08]. As s_rules.py
  noted before the run, rho in W3 divides by the single-image H of W1. There the full rewind reaches only 0.21, so the rule
  cannot tell edits apart in W3. It stays a failed prediction.
- **P2** pass: strict harm arm +0.12 [0.07, 0.17] in W1 and the same in W3 (0.74 to 0.86 in both).
- **P3** pass in both wordings: the fit beats the four uniform resets (by 0.12 to 0.66 in W1), the layer means (0.09 [0.04,
  0.14]) and the mean of three shuffles (0.14 [0.10, 0.19]) in strict(harm) + strict(separation).
- **P4** pass in both: no uniform reset is a repair. Outside P4: the layer means and one of three shuffles also meet the
  repair rule in W1, so the head pattern makes the repair better but is not required for one.
- Limits: yes/no accuracy in the separation arm falls by 0.11 [0.08, 0.14] in W1, last-image strict stays at 0.00-0.01, the
  harm arm stays below one image alone (0.86 against 0.95), and only 0.8B is tested.

Post hoc (posthoc_s.py, results/posthoc/s_posthoc.json, exploratory). In sensitivity, attention layers 15 and later (0.8B,
2B) and 19 and later (4B) return 0.00 of the usual value when taken alone. The fit beats each of the three shuffles
separately in both wordings (smallest difference 0.07 [0.02, 0.12]). Relative to what the full rewind gains in the same
wording, the fit recovers 1.09 [1.02, 1.18] in W1 and 1.78 [1.60, 2.02] in W3.

## U battery: does the repair exist at 2B? (registered 2026-12-23 12:00 IST, before any U run)

Why. The repair of R5 is fitted and replicated at 0.8B only, which is the main limit of that result. 4B has no harm to
remove. 2B has harm (S battery: 2.31 [1.99, 2.62] on scenes 3700-3799), and there the full rewind recovers only 0.40 of
it, so 2B is the only other size where the question can be asked, and it is a harder case. NaturalBench photos are not
used: the harm at 0.8B is not readable there (S battery: 0.12 [-0.00, 0.24]), so there is nothing to repair.

Known before registration: all S and R results, including the 2B values above, usual strict accuracy at 2B 0.98 (first
image), 0.17 (last image), 0.87 (harm arm), 1.00 (one image). No edit other than the full rewind and the
key/value cells of L4 and L5 has been scored at 2B.

Setup (u_repair.py, rules in u_rules.py). Qwen3.5-2B, float32. Fit on dev scenes 2100-2149 with the procedure and the
hyperparameters of R5, unchanged (80 steps, batches of 8, lr 0.05, start 0.5). Judged on scenes 4600-4799 (n = 200),
which no experiment has used. Cells: usual, rw, the fitted edit, the first-order edit at 0.25 and 0.5, the controls of
the S repair (uniform 0.25, 0.5, 0.75 and the fit's mean, layer means, three head shuffles), a rewind of layers 0-7, and
fit08, the frozen 0.8B edit, which has the same shape. Wordings W1 and W3. Unlike in the S repair, W3 is compared with
its own single-image score. Thresholds are those of T2, R5 and S: rho >= 0.5 (lower end >= 0.25), cost <= 0.10 (upper
end <= 0.20). The gradients are taken score by score to save memory. On a toy function they equal the joint gradient
to 6e-8, and the fit equals the loop of r_repair.py to 4e-7.

Validity. theta = 0 and 1 reproduce the usual and the rewound pass within 1e-3, or the run stops. The gradient check of
R5 addendum 1 (5%) decides whether U4 is read. It does not affect U1, because the edit is judged on fresh scenes however
it was found. If the lower end of the harm interval is not above 0 in a wording, that wording is not read.

Predictions (W1 decides, W3 is reported next to it):
- **U1** the fitted edit is a repair at 2B (low confidence).
- **U2** it recovers more harm than the full rewind: paired rho(fit) - rho(rw) has a lower end above 0 (medium).
- **U3** none of the uniform edits is a repair (medium).
- **U4** no certificate exists on the mean gradients, and the cross-fitted first-order effect on harm is above 0 (medium).
- **U5** the frozen 0.8B edit is not a repair at 2B (low confidence).
Descriptive: a second fit with another batch order (seed 1) and its agreement with the first, strict accuracy for the
last image, yes-no accuracy, layer means and shuffles.

What follows. U1 holds: the repair exists at two sizes. If the layer means or a shuffle also meet the rule, no claim about
heads is made, as in S. U1 fails: the paper says that the repair is shown at 0.8B only and was not found at 2B, in the
main text. If the two seeds disagree on U1, the result at 2B is reported as unstable, and seed 0 stays the registered one.

## Note on paths (24 Dec 2026)

After all runs above, the folder `paper_v4_math/` was renamed to `paper_math/`. No registered text or script was edited, so
paths in them use the old name. Source files under `kaggle/output/*/src/` that git already held were removed. Their blob ids
are in `kaggle/output/SRC_MANIFEST.txt`, and every run's copy of this README, as registered before that run, is kept.

### U addendum 1 (24 Dec 2026, before any U run)

The run moves from Kaggle to the new GPU machine (DECISIONS D27). `kaggle/launch_u.py` was never used. Scripts, scenes, cells,
rules and predictions are unchanged. The environment is the locked one (project.yaml), dtype float32 as registered, and it
starts only after the E007 rerun on the new machine agrees with its stored summary. From the repository root:

```
uv run python paper_math/experiments/u_repair.py --smoke --out /tmp/u_smoke
CUDA_VISIBLE_DEVICES=0 uv run python paper_math/experiments/u_repair.py --fit-seed 0 --out paper_math/experiments/results/U/U2s0
CUDA_VISIBLE_DEVICES=1 uv run python paper_math/experiments/u_repair.py --fit-seed 1 --out paper_math/experiments/results/U/U2s1
uv run python paper_math/experiments/u_rules.py paper_math/experiments/results/U/U2s0 paper_math/experiments/results/U/U2s1
```

The smoke test must print `path_ok` true and `finite` true. On one GPU the two fits run one after the other. Seed 0 is the
registered fit, seed 1 is descriptive.
The toy check quoted in the registration can be repeated with `uv run python paper_math/experiments/u_test_toy.py` (no model).
