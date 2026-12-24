# Theory direction and planned experiments (24 Dec 2026)

Why these experiments exist, what each could show, and what is already known. The checklist is in [TODO.md](../TODO.md).
**Nothing here is pre-registered and nothing has run.** Thresholds are first proposals made without data. Each experiment
gets its own folder, README, configs and gate entry before its first run.

Replaces `archive/draft3_merged/EXPERIMENT_PLAN.md`, which was written for a draft that is now archived. Background:
[DECISIONS.md](../DECISIONS.md) D23 (data), D24 (E021), D25 (theory direction), D27 (two papers).

## 1. The question

Where is attribute binding lost, and would a large enough embedding keep it? Can that be answered for every dimension
`d`, with a general method instead of hand-picked probes?

Notation, for two objects: score both images against both captions. `H` is the interaction (does the right pairing win),
`A` and `B` are the image and caption offsets. Pairing is `H > 0`. Strict is `H > max(|A|, |B|)`. For a dual encoder,
`H = 1/2 <dI, dT>`, where `dI` and `dT` are the image and text differences between the scene and its swap.

## 2. Dimension is not what loses binding

Checked numerically with [check_binding_levels.py](check_binding_levels.py) (synthetic vectors, no model):

- `d = 1` is enough to give every two-object swap the right sign.
- `d = 2` is enough to rank each of 450 two-object scenes above all others, if embeddings can be placed freely. The
  smallest margin is 9.7e-5, so the useful question is about **margin**, not about whether a placement exists.
- A bag-of-words embedding gives `H = 0` for every `d`.

**Prior work owns most of this.** Kin Ian Lo, *The Limits of Binding in Dual Encoders* (arXiv 2608.15971):

- The constituent-ranking axioms are satisfiable exactly when `k <= floor(N/2)` (`N` the dimension, `k` the number of
  atoms in a scene), so no dimension bound at deployed sizes explains swap failure (Prop. 6.1).
- The reward of the contrastive objective for binding is at most `(pi + pi_impl) log 2` plus an exponentially small term,
  where `pi` is the rate of swap negatives.
- Left open there: the exact dimension needed for a fixed margin (Appendix J.4, item 1).

Neither paper cites it yet. Uselis et al. (arXiv 2605.31503) is also close: controlled models do learn to bind.

### What our stored CLIP numbers say

Cosine between matched `dI` and `dT`, from `archive/clip_results/summary.json` (7 encoders, `g0.group`):

| Quantity | Range |
|---|---|
| Mean over scenes, "red circle" captions | +0.014 to +0.042 |
| Mean over scenes, four other caption forms | -0.013 to +0.020 |
| Standard deviation over scenes | 0.048 to 0.144 |
| Mean after a learned linear map, "red circle" captions, random split | 0.63 to 0.75 |
| Same, on unseen shape pairs | 0.50 to 0.66 |

- **Do not write that 0.01 to 0.04 is "chance level".** Independent directions have mean cosine 0. The values near 0.035
  at `d = 512` are the mean of the *absolute* cosine, a different quantity. For the standard caption form, draft 2 reports
  0.033 for matched swaps in CLIP B/32 against -0.001 when the shapes are mismatched, so a small real signal is there.
- The spread over scenes is above the 0.044 (`d = 512`) and 0.036 (`d = 768`) of independent directions. The towers are
  not simply unrelated. Scenes differ in sign, and the average is close to zero.
- A linear map aligns much of it, so the information is present on both sides. Draft 2 also found that such maps do not
  transfer across caption distributions.

### Where dimension could still matter

A recurrent state has a fixed size, while an attention cache grows with the input. That is the Qwen3.5 side, and it is the
question closest to the empirical paper's aim. Prior work on this has not been searched.

## 3. Proposal: binding levels

Take `k` objects with `k` colours and `k` shapes. A scene is a permutation. Score every scene against every caption to get
a `k! x k!` matrix. Relabelling the objects acts on both sides, so the matrix splits into the irreducible representations
of the symmetric group `S_k`:

- **Level 0:** which words are present, no binding.
- **Level 1:** which colour goes with which shape, one object at a time.
- **Level t:** information that exists only in groups of `t` objects.

For `k = 2` this is exactly `H`, `A`, `B` and the mean. It needs no probe, layer or patch choice, and works for any model
that returns a score, so the same measure covers encoders and Qwen3.5.

**Statement to prove, for every `d`.** If one tower's embedding is a sum of terms that each depend on at most `t` objects,
the matrix has no component on a partition `lambda` of `k` with `lambda_1 < k - t`, and

    rank <= sum of dim(lambda)^2 over lambda with lambda_1 >= k - t

For `t = 1` this is `1 + (k-1)^2`, whatever `d` is. The script agrees for `k` = 2, 3, 4 and `d` = 4, 512, 4096: rank 5
(`k = 3`, `t = 1`), 10 (`k = 4`, `t = 1`), 23 (`k = 4`, `t = 2`).

Limits, to keep in view:

1. **Not proved here.** The check is numerical. The underlying fact about functions on `S_k` is standard representation
   theory, so any novelty is in using it for binding. One literature search found no such use. That is not enough to
   claim novelty.
2. **It holds for raw dot products.** Dividing by the norm of a sum over objects mixes levels, because the norm depends on
   the scene. CLIP scores are cosines. Either analyse the vectors before normalisation or bound the leak.
3. `k = 2` cannot show anything above level 1. Three objects are the minimum for a new result.
4. A sum over objects can still bind. Level 1 is not a failure. The levels say what kind of binding a model uses, and `H`
   and strict accuracy say whether it is right.
5. On a yes/no model, the level of the logits describes the whole computation, not one layer.

## 4. Methods that search instead of hand-built probes

Motivation: Sutton's *The Bitter Lesson* argues that general methods built on search and learning beat hand-designed
knowledge. That essay is about building capable systems, so using it for explanation is an analogy, not a result.

The rule taken from it: learn the intervention or the subspace by optimisation, then judge it on held-out data. A strong
enough search always finds something, so each learned explanation needs:

- an **exact null**, a quantity that must be zero by symmetry;
- a **held-out test** on fresh scenes and another wording;
- where possible, a **proof that no such edit exists**, so that failure also means something.

The fitted head-level repair in [paper_math/experiments](../paper_math/experiments/README.md) is a first case. It passed in
wording W1 and failed in W3, which is why the controls stay. Call this a "meta-method". "Meta-heuristic" already means
generic search such as simulated annealing.

## 5. Experiments

IDs E030 to E040 and scene seeds 6000 to 6949 are reserved here. Seeds 4000 to 5499 are used by E020 to E023 and the U
battery. None of these uses ColorSwap or NaturalBench (D23).

"Paper" says which of the two it could support: **E** empirical, **M** math.

| ID | Question | Paper |
|---|---|---|
| E035 | Do "first / second / third" depend on the inherited state with three images? | E |
| E036 | Is the state dependence specific to Qwen3.5? | E |
| E040 | Which binding levels does Qwen3.5 lose after an earlier image? | E, M |
| E037 | Which binding levels do real encoders have with 2, 3 and 4 objects? | M |
| E038 | Do the levels change with embedding width? | M |
| E039 | Trained from scratch, is it width or swap negatives that creates binding? | M |
| E032 | Do the probes hold on unseen colour-shape combinations? | archive, or M |
| E030 | Do the archived shared-patch numbers reproduce? | archive only |

### E035 Three images
- **Setup:** twin scenes at 0.8B and 4B. Reset the state at image 2 or image 3, with another image's state as donor.
- **Gate:** 20 scenes (6100-6119). D17 identities hold, and usual "both" is at least 0.60.
- **Test:** 300 scenes per size (6120-6419).
- **If the gate fails:** report that ordinals past two are not followed. No test.

### E036 A second hybrid family
- **Candidates:** LFM2-VL-1.6B first (short convolutions with attention, no recurrent matrix), then InfiniteVL (Gated
  DeltaNet). Check both licences and the model code first.
- **Prediction for LFM2-VL, to register:** the reset does *not* remove the word effect. E021 found both the matrices and
  the convolution buffer carry it for images in Qwen3.5-4B, so the prediction can fail. Either result is informative.
- **Gate a, no GPU:** the code allows each layer's state to be saved and restored.
- **Gate b:** 30 scenes (6420-6449). Rerunning from a saved state gives the same logits within 1e-3, and usual "both" is at
  least 0.60.
- **Test:** 300 scenes (6450-6749). If a gate fails, report "could not instrument" and stop.

### E040 Binding levels in Qwen3.5
- **Setup:** three objects, all 6 scenes against all 6 yes/no questions. Conditions: alone, after an unrelated image, and
  after an unrelated image with the state reset.
- **Why:** it asks *what kind* of binding an earlier image removes, which is the aim of the empirical paper (D27).
- **Gate:** 20 scenes (6850-6869) at 0.8B. The level split sums to the total, and level 1 when alone is above its
  value with shuffled questions.
- **Test:** 80 scenes (6870-6949), all sizes. If the gate fails, the model does not bind three objects well enough to ask.

### E037 Binding levels in encoders
- **Setup:** the 7 archived encoders, 2 to 4 objects, raw and normalised embeddings. Needs `code/synth.py` extended to
  three and four objects.
- **Null:** a sum over single-object embeddings, where everything above level 1 must be 0 before normalisation.
- **Gate:** 20 scenes per `k` (6750-6769). The null is below 1e-6 of the total, and `k = 2` reproduces `H`, `A`, `B`.
- **Test:** 80 scenes per `k` (6770-6849), with intervals over scenes.
- **What would change our mind:** clear energy above level 1 in real encoders means a sum over objects is a wrong model.

### E038 Embedding width in released models
- **Setup:** the E037 measure on OpenCLIP LAION-2B models with `d` of 512 (B/32), 768 (L/14), 1024 (H/14) and 1280 (bigG/14).
  Confirm names, widths and licences from the model cards.
- **Limit:** width and tower size grow together, so this can only show that a wider released model does *not* help. It
  cannot show that width is what helps. E039 separates them.
- **Needs:** E037 gate.

### E039 Width against swap negatives, trained from scratch
- **Setup:** small dual encoders on synthetic scenes. Sweep `d` (8 to 1024) against the rate `pi` of swap negatives (0 to
  0.5), five seeds per cell.
- **Prediction, to register:** pairing rises with `pi` and hardly with `d`, once `d` is past a small minimum. This
  partly repeats Lo's simulation. The new parts are the width axis and the levels.
- **Gate:** 2 widths by 2 rates. All four cells learn which words are present (replacement accuracy at least 0.95).

### E032 Probe generalisation
- **Setup:** 36 colour-shape combinations with 6 held out whole. Twins and repeated captions stay in one split. Principal
  angles at ranks 2 to 64, against 1,000 random subspaces.
- **Cost:** embeddings only, no gate.

### E030 Rebuild of the archived shared-patch result
- **Why:** the archived drafts report 99.0 and 98.8 strict accuracy, with no code or result file in the repository.
- **Status:** needed only if those numbers are used again. Until it passes, **no draft may quote them**.
- **Gate:** 7 encoders, 100 scenes (6000-6099). Additive shared patch at least 0.90 strict on CLIP B/32 and B/16, pooled at
  most 0.10, shuffled map at most 0.60.

### Dropped or merged
- **E031 (where the ColorSwap gains come from): dropped.** ColorSwap is not approved for use (D23).
- **E033 (three and four objects): merged** into E037.
- **E034 (more encoders, CompoSET): on hold** until the CompoSET licence is checked. E038 covers more encoders.

## 6. Order

1. Rerun the E007 gate on the new GPU and compare with the stored summary ([project.yaml](../project.yaml)). Nothing else
   counts before that passes.
2. Finish what is already registered: E018, E020 to E024, U battery.
3. Gates for E035, E036a and E037. These can run in parallel.
4. E040 and E039, then E038.
5. Return to the proofs with whichever pattern survives: the level bound, then the effect of normalisation, then margin.

The ARR deadline is 4 Jan 2027. Steps 1 and 2 already feed the empirical paper, so they come first. Steps 3 to 5 should not
hold up a submission.

## 7. Decisions for the user

1. A non-hybrid control such as Qwen3-VL would show whether the effect is about hybrids at all. D15 excluded it.
2. LFM2-VL or InfiniteVL first in E036. LFM2-VL is recommended.
3. Whether the binding levels belong in the math paper. D27 asks for a closed form about attribute binding, and the rank
   bound in section 3 is a candidate, not yet a result.
