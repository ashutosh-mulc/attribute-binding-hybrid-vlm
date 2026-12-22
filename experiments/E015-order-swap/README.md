# E015: Does the inherited DeltaNet state decide which image is "first"? (gate G15)

_Pre-registered 2026-12-22, before any scored E015 run. A smoke test preceded it (see Disclosure). Do not edit the
sections above "Results" after a run exists. Dev scenes, Qwen3.5-0.8B float32, one Mac (Apple GPU), no Kaggle quota._

## Question
E011/E012 (dev; test at both sizes) and E013/E014 (ColorSwap) showed that the second of two look-alike images needs to
inherit a state that **has read an image**: the state of an unrelated image works (0.8B test strict 0.87 -> 0.85), a state
that has read no image does not (-> 0.04). In every condition so far the first image was processed from the clean state
and the second from an "after an image" state. Does that difference in state **decide which image the words "first
image" pick out**, or does token order / position decide it, with the state only needed to make the two different?

Test: reverse the marks while keeping token order, positions and the attention cache unchanged. The first image P is
processed from the state left by an unrelated image O (marked); the second image Q is processed from the clean state
(unmarked).

## Hypotheses
- **H-state.** "First image" picks the image whose state has read no image. Under the swap the answer about the first
  image follows Q: H < 0.
- **H-position.** Order and position pick it; the state only has to differ. Under the swap the answer still follows P:
  H > 0.

## Setup (code/qwen/g15.py; its docstring is the exact definition)
- Machinery of E010 (g10.py `Probe`, `encode`, identities), imported unchanged. S0 = DeltaNet recurrent + conv states
  after the 3-token chat prefix; SO = the same after the chat prefix and O's block (O = image A of the next scene, as
  in g7.py). Only DeltaNet states are replaced, in all 18 layers.
- Variants (P's block starts from / Q's block starts from): **usual** S0 / after P; **rw** S0 / S0 (E007 rewind);
  **markP** SO / after P-from-SO; **swap** SO / S0.
- Arms: **recall** (question about the first image; Q = P's colour-swapped twin) and **pair** (question about the last
  image; P = the target's twin; also each variant with the question hidden from P's block, `_R6`). Formats U (E007
  prompt, wording W1) and L (`Picture N:` labels, wordings W1 and W2), as E010.
- Sample: dev seeds 2100-2149 (50 scenes), one run: `--start 100 --n 50 --device mps`.
- Validity (first scene): g10.py identities (split, no-op mix, plain forward; both formats) and I15_c0split (this
  script's usual path vs one chunk, <= 1e-4); every score finite.

## Gate tier (G15), computed by `scripts/e015_gate.py`
| Check | Pass |
|---|---|
| valid | identities within their limits (1e-4 same route, 1e-3 plain forward), every score finite |
| c1 | recall, format U, W1: strict(usual) >= 0.70 and strict(rw) <= 0.20 (the effect this test builds on reproduces) |

G15 passes iff valid and c1; it says the probe is informative. **The reading** is decided by the primary verdict, on
recall / format U / W1 / swap, from per-scene H: **state** if the 95% CI of mean H is below 0 and pairing (share of
H > 0) <= 0.30; **position** if the CI is above 0 and pairing >= 0.70; **neither** otherwise. The same verdict is
logged for swap in format L (W1, W2) and for markP. Thresholds are first proposals written without swap data.

What follows:
- state: the paper can say the inherited state tells the model which image is which (attention holds what each image
  shows, the state holds which image it is), within this setting; a test-tier run at both sizes is then justified.
- position: the state's role is to make the two images different, not to order them; the paper says "a state that has
  read an image", as E012 already supports, and drops any "which image" wording.
- neither (e.g. H near 0, Yes to everything): marking both or reversing them confuses the model; report as such.
- G15 fails: the run cannot speak to the question; (human).

Cost: 19 s per scene in the smoke test, about 16 minutes for 50 scenes.

## Disclosure (written before any scored E015 run)
- Known before: E007/E009-E014 results, including dev seeds 2100-2129 (E010, E011) and 2100-2149 (G7) in other
  conditions, and E011's sw_other on these dev scenes (recall 0.87). No swap or markP condition has ever been run.
- Smoke test, 2026-12-22: 2 scenes, printed only identities (largest 2.5e-5), finiteness and timing; no score was
  printed or saved.
- `scripts/e015_gate.py` was tested on E007 test scores mapped onto the E015 keys (usual, rw, a row-flipped copy as
  swap, usual as markP): it returns c1 pass and the verdicts state / position / neither as constructed.
- Apple GPU (MPS) float32, as E010-E011. Files uncommitted at run time; sha256 stored in the summary.

## Results
Run: `code/qwen/g15.py --start 100 --n 50 --route-n 1 --device mps` (Qwen3.5-0.8B float32, Apple GPU, dev seeds
2100-2149, 1,212 s), summary `results/qwen/E015/main/g15_summary.json`, log `results/qwen/E015/main.log`; gate by
`scripts/e015_gate.py` into `results/qwen/E015/gate.json`. Valid: identities <= 2.5e-5, every score finite.

| Check / verdict | Value [95% CI] | Outcome |
|---|---|---|
| c1 | usual strict 0.92, rw strict 0.04 | pass |
| **primary: recall, U, W1, swap** | H -3.75 [-4.38, -3.10], pairing 0.00 | **state** |
| recall, L, W1 / W2, swap (logged) | H -1.81 [-2.11, -1.52] / -1.67 [-1.93, -1.42], pairing 0.00 / 0.00 | state / state |
| recall, U / L W1 / L W2, markP (logged) | H 1.53 / 2.13 / 2.32, pairing 0.96 / 0.94 / 0.92 | position |

Strict accuracy, format U (W1), 50 scenes (pair = question about the last image, twin first):

| P's state / Q's state | Variant | recall ("first image") | pair ("last image") | pair, question hidden from P |
|---|---|---|---|---|
| clean / after P | usual | 0.92 | 0.00 | 0.80 |
| clean / clean | rw | 0.04 (Yes to 89%) | 0.06 | 0.98 |
| after O / after P | markP | 0.76 | 0.00 | 0.78 |
| after O / clean | swap | **0.00** (H -3.75) | **0.78** (H 2.76) | 0.98 |

Format L ("Picture 1:" / "Picture 2:", either wording) gives the same pattern: swap recall 0.00, swap pair 0.74-0.76,
usual pair 0.00-0.16.

**Decision: G15 passed; primary verdict state.** In Qwen3.5-0.8B, reversing which image inherits an "after an image"
state, with token order, positions and the attention cache unchanged, moves the answer to the other image in all 50
scenes, with or without Picture labels and also when the question names "Picture 1". Read together with the pair arm:
0.8B answers from the image whose state has read no image before it, whatever the question says ("first" or "last"),
because it cannot select by the order word (usual pair 0.00). When both images carry an "after an image" state (markP)
position breaks the tie (0.76); when neither does (rw), nothing distinguishes them and the model answers Yes to almost
everything. So at this size the inherited state decides which of two look-alike images is the default one; whether it
also sets what the words "first" and "last" refer to needs a model that follows those words (4B: pair 0.90 in E007).
Limits: dev scenes (seen in other conditions), 50 scenes, 0.8B only, one unrelated image per scene as the marking
state; a probe, not paper evidence. Unlocks: a test-tier order-swap run at both sizes.
