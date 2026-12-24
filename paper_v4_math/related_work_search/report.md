# Related work search for the math paper (23 Dec 2026)

Nothing in `paper/` was changed. Proposed text and BibTeX are in this folder.

## Overlap with the paper's claims

| Paper claim | Prior work | What stays yours | Suggested action |
|---|---|---|---|
| Theorem 1, order symmetry | Cheng et al. 2026 (arXiv 2611.28612): with permuted tokens and positions, a mask with M_pi = Pi M Pi^T and exact arithmetic, a softmax transformer is permutation invariant. This covers channels `p` and `a`. They also test it on image reordering. | Recurrent channels `y` and `z`, any layer functions, the machine check, the mirror theorem. The words "recurrent", "Mamba", "linear attention" and "state space" do not appear in their text. | Cite, and claim novelty for the recurrent routes and the four-route set, not for the invariance argument. |
| Theorem 5, interactions are not scale-free | Loftus 1978, Wagenmakers et al. 2012: a non-crossover interaction can always be removed by a monotone rescaling. Your hypotheses describe that case. | The Lean proof. The statement "any real value r" is a small extension in form. | Cite next to the theorem. Consider calling it a Proposition. |
| Key-value entries alone restore the contrast (R3) | Liang and Jha 2026 (arXiv 2612.23920): keeping only the recomputed KV cache preserves 70 to 93% of a prefill shift, on text. | Images and image order. | Already cited in Results. Say it in Related Work too. |
| Single-channel ablations can mislead | Vaidyanathan et al., NeurIPS 2026 (arXiv 2606.27510): patching effects contain interaction terms. | The single-image control. | Cite. |

A further overlap is already credited in Preliminaries and Appendix A: the decision decomposition and the strict criterion are in Anudeep and Poddar (arXiv 2611.30538, Appendix J), which I checked. This search did not surface it on its own, so assume other overlaps can still be missing.

In these searches I found no work that proves what closing the recurrent routes forces in a hybrid decoder, or that asks what a second image inherits from the recurrent state. This is a bounded search, not proof that none exists.

## Errors in the current Related Work

1. **"Lean has been used to formalise neural networks and to verify circuits [Hadad]."** Hadad et al. use the alpha,beta-CROWN neural network verifier. The word "Lean" does not appear in their full text.
2. **"Removing the recurrent state leaves most of it" (Shin).** Their figures are 66 to 97% while the convolution cache still passes the last visual tokens, and 33 to 69% once it is cleared too.
3. **"These studies consider one image in context."** Feng and Steinhardt study text only.

Smaller point: Dubovikov et al. qualify the persona result on Qwen3.5-4B and 9B, so cite persona to Afendulev et al. alone.

## Sources to add

In the compact version:

| Key | Work | Why |
|---|---|---|
| `cheng2026permutation` | Shared positions and blocked attention, arXiv 2611.28612 (preprint) | Closest to Theorem 1 |
| `loftus1978interaction` | Memory & Cognition 6(3) | Origin of removable interactions |
| `wagenmakers2012removable` | Memory & Cognition 40(2) | Modern statement of the same |
| `vaidyanathan2026mediators` | NeurIPS 2026 | Interactions hidden in patching |
| `tian2025position` | CVPR 2025 | Position bias across multiple images |
| `haviv2022positional` | Findings of EMNLP 2022 | The causal mask alone can carry position |
| `arora2024jrt` | arXiv 2407.05483 | Recurrent recall depends on input order |

Optional, only in the full version (16 sources in the .bib, including the seven above):

| Key | Why |
|---|---|
| `zaheer2017deepsets`, `lee2019settransformer` | Permutation invariance by construction, the idea behind the Theorem 1 proof |
| `kinder2025positional` (ACL 2025) | Set encoding, the source of the shared-position design |
| `paruchuri2026order` (preprint) | None of 18 multimodal models audited was order invariant |
| `merrill2024illusion` (ICML 2024) | Limits of state tracking in state-space models |
| `pioro2024soup` | Mixing recurrent states between contexts |
| `lemercier2026poisoning` (Findings of EMNLP 2026) | Short inputs overwrite hidden state, close to your harm from an unrelated image |
| `mcgrath2023hydra` | Components compensate for ablations |
| `viswanathan2026heads` | Lean proofs about attention expressivity |

Also seen, not in the .bib: [SceneOne](https://arxiv.org/abs/2612.01895), a preprint reporting that open VLMs miss content in the first image more than in the second. Relevant if you discuss the first-image preference at 0.8B.

## Proposed text and page fit

| File | Result of a test build in a scratch copy |
|---|---|
| `related_work_compact.tex` | Fits. Retested after the latest edits to the paper: the body ends at the same point as without it, at the very bottom of page 8, so there is now no spare space. No semicolons or em dashes. |
| `related_work_full.tex` | Does not fit. The body runs about 20 lines onto page 9. |

The compact version drops the Sharma et al. (Mamba tracing) citation to save space.

Both test builds also used one edit in `sections/framework.tex`. Replace "A strictly increasing recoding keeps the ranking" with:

> This is the removable interaction of \citet{loftus1978interaction} \citep[see also][]{wagenmakers2012removable}: a strictly increasing recoding keeps the ranking

To apply: copy the .tex over `paper/sections/related_work.tex`, append `new_refs.bib` to `paper/refs.bib`, and make the framework edit.

## How this was searched and checked

- 16 web searches over order sensitivity, position and mask routes, recurrent-state theory and interventions, formal proofs, and interactions.
- The 37 existing entries with arXiv IDs match the arXiv records on title, author count and first author. The other 7 entries were not checked.
- New entries were checked against arXiv, Crossref or the ACL Anthology.
- Claims were checked from abstracts, plus passages of the full text for Cheng, Hadad, Dubovikov and Wagenmakers. No paper was read end to end, so method weaknesses are not assessed.
- Methods citations in the current text (Winoground, ARO, delta rule, activation patching, attention knockout, mediation, Harsanyi, Shapley) were not rechecked for content.
- Not searched: OpenReview, Google Scholar, Semantic Scholar, forward or backward citation chasing.
- Most close work is from 2024 to 2026 and much of it is unreviewed preprints.

This search and draft were produced with AI assistance.
