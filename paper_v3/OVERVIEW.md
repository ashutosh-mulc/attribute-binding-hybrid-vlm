# Paper overview (state on 2026-12-22)

Venue: ACL Rolling Review, January 2027 cycle (deadline 4 Jan 2027 AoE). Draft: `paper_v3/` (title still
"The Memory That Leaks Also Separates"). Model family: Qwen3.5 only (D15).

## The claim the evidence now supports

In Qwen3.5, an image is told apart from the image before it through the Gated DeltaNet state it inherits. The second
image needs a state that **has read an image**; the first image's own content is not needed. The early DeltaNet layers
carry this. Removing it leaves the model unable to say which of two look-alike images a question is about.

Secondary: the same state lets an earlier image affect a later one, but the cost is small (0.8B) or absent (4B).

Suggested title: *The Memory That Separates: How Hybrid Vision–Language Models Tell Images Apart*.

## Evidence (strict accuracy on test items unless marked; all rules fixed before the runs)

| Finding | Qwen3.5-0.8B | Qwen3.5-4B | ColorSwap, 0.8B | Source |
|---|---|---|---|---|
| First image answerable with its twin second | 0.87–0.90 | 1.00 | 0.80 | E009, E012, E014 |
| ... after resetting the inherited state | 0.03–0.04 | 0.03 | 0.00 | E009, E012, E014 |
| ... with an unrelated image's state instead | 0.85 | 0.99 | 0.78 | E012, E014 |
| ... resetting only the first third of the layers | 0.08 | 0.17 | — | E012 |
| ... resetting only the other layers | 0.84 | 0.96 | — | E012 |
| Twin shown first captures the last-image answer | 0.01–0.04 | 0.89 (no capture) | 0.20 | E007, E009, E014 |
| ... repaired by hiding the question from the first image | 0.73–0.77 | 0.98 | 0.77 | E009, E012, E014 |
| Cost of an unrelated earlier image | 0.94 → 0.73 | none (1.00) | 0.83 → 0.79 | E007, E014 |
| Paraphrased captions | same pattern | same pattern | — | E012 (S6) |
| "Picture 1:" labels | rewind still costs 0.60–0.70 (dev) | — | — | E010 (dev only) |

Mechanistic route results (E006/E007): the earlier image's effect on a later one travels through the DeltaNet state,
not through attention or positions (rewind recovers the loss; attention masks and position shifts do not).

## Proposed structure (8 pages)

1. Introduction: multi-image input in hybrid models; the question "how does the model know which image is which?";
   findings as bullets.
2. Related work: hybrid/linear-attention analyses (Shin et al. on Qwen3.5 caches; hybrid LM division of labour),
   multi-image leakage in attention-only VLMs, binding benchmarks (ColorSwap, Winoground).
3. Setup: Qwen3.5 architecture, scoring, twin scenes, ColorSwap, binding measures, splits and rules.
4. Interventions: rewind, state swap, layer-subset rewind, masks, position shift; identity checks.
5. Results: (a) the state an image inherits is what separates it; (b) any image's state works; (c) early layers;
   (d) capture and its repair; (e) the cost of an earlier image is small; (f) ColorSwap; (g) robustness.
6. (Optional) A linear account of the state (from `paper_v4_math/`), only the parts the results test.
7. Limitations: one family, generated images, two images, no deployable fix.

## Open before submission

- E014 4B on ColorSwap (running on Kaggle, 22 Dec).
- E015 (other session): does the state decide which image counts as "first"? Would turn finding (b) into a mechanism.
- Decide on the math section and on additional models and datasets.
- Rewrite title, abstract, introduction and results around separation; simulated review; citation check.
