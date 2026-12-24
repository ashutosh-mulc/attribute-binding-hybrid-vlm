# Who claims what: the empirical paper and this theory paper

Status: applied to the theory paper on 23 Dec 2026 (DECISIONS D20). Since 24 Dec the empirical paper is `paper_empirical/`
(D27), and the merged draft is archived. ARR allows no overlap in stated contributions, so each claim has one owner. The
other paper may use the result only as a cited premise, never in its abstract or contribution list.
This file is not part of any registration. The registered sections of experiments/README.md stay as they are.

## Empirical paper: what the inherited state does
| Claim | Evidence |
|---|---|
| An unrelated earlier image harms the next one at 0.8B, through the inherited state | E006, E007 |
| Resetting the state costs the model the ability to answer about the first of two look-alike images (scenes, ColorSwap, photos, base models) | E009, E012, E014, E016, E017 |
| The early DeltaNet layers (0-7) carry the separation, both sizes | E011, E012 (S4) |
| The words "first" and "last" stop selecting an image without the inherited state (order-word sensitivity) | E019 |
| State-swap effects: another image's state keeps the effect, and swapping who inherits moves the answer | E012, E015, E018 |
| Independent block prefill, and one generic state as its repair | E020 |
| What the state must have read, and matrices against convolution buffer | E021 |

## Theory paper: what the architecture allows, and what a repair needs
| Claim | Evidence |
|---|---|
| Four channels carry order. Closing all four forces order-blindness, and exchanging the donor mirrors the decision | Lean (Twin, Channels, Paths). T1.0, and the exact donor mirror of the R battery |
| Which sets of channels carry the contrast, with the single-image control, and why a dividend depends on the scale | T1, T1b, R1, R4, S (F1-F7). Lean (Metric) |
| Which tensors hand the order signal to the question (attention key-value entries, by part and by layer) | R3, S (L1-L3, L6, N1), 2B run R2 |
| When an edit can remove harm and keep separation: criterion, certificate, fitted edit, controls. The layer resets are the baseline that fails | Lean (Decoupling, Repair, FiniteRepair). T2 (harm and separation per layer subset), R5, S (L4, L5, P1-P4) |
| The delta rule's algebra and its check on the kernel | Lean (DeltaRule). T3 |

## Shared material, claimed by neither
- The contrasts H, A, B and "strict iff H > max(|A|, |B|)" come from Anudeep and Poddar (arXiv 2611.30538, Appendix J).
  Pairing is GroupMatch (Zhu et al. 2026), strict is Winoground's group score. Both papers cite all three.
- The usual and rewound rows of S and R (scenes, photos, 2B, harm arm) are reference rows here. They repeat claims of the
  empirical paper and are cited to it.
- The harm of an earlier image and "one state does both" are premises here, cited to the empirical paper.

## Open
- The user wants the fix in the empirical paper (24 Dec, D27). The repair row above still gives it to this paper. Not changed yet.
- E021 (24 Dec): the carrier is "mixed" for images, so both papers say "inherited state", not "recurrent state" (D24).
- Rows above that cite ColorSwap lose that evidence: it is not approved for use (D23).
- If S rule P1 fails, the repair is reported as not replicated. If P3 or P4 fails, no claim about heads is made.
- The two papers cite each other, state the differences, and each uploads an anonymised copy of the other (ARR CFP).
