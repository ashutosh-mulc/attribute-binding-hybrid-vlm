# Review 1 of paper_merged (pasted by the user, 23 Dec 2026): fix tracker

Overall verdict of the review: leans to accept. Reservations: scope and mechanism. The user's reading: the merge exposes
the paper because it joins two different failures. The fixes below narrow the claims and add what the files already hold.

## Fixed in the text (23 Dec)
| Review point | Where |
|---|---|
| Abstract must separate the 99% additive result (rendered) from the ColorSwap full-phrase gains | abstract, Sections 1 and 4.3 |
| Unrelated image: rewind restores the interaction but strict accuracy only 73 to 85 (baseline 94) | abstract, Section 1 |
| The two halves diagnose different failures | abstract, Section 1, Discussion, Limitations |
| Joint DeltaNet state, not matrices specifically | Section 5.4, Limitations |
| Donor rescue is compatible with the attention cache, no image-order code | Section 5.4, Limitations |
| Contextualised patches, selected patch need not be on the object | Section 4.2, Limitations |
| ColorSwap gains do not isolate the cue-agreement mechanism, lexical rule covers 689 of 1,000 pairs | Section 4.3, Discussion, Limitations |
| Training-caption claim stronger than the evidence | Section 4.4 (now a hedged exposure account) |
| Closest work ConstraintBind, plus ABE-CLIP and BindCLIP | Section 2 (three differences, no practical-advantage claim) |
| "no recalibration" overstated: only additive offsets, not reranking | Sections 2 and 3 |
| Subspace result: modest vs random, far below concepts, rank 8 only, "energy" ambiguous | Section 4.1, appendix |
| Additive query normalisation | Section 4.2 (not renormalised, exactly additive) |
| Probe split protocol | Section 3, Limitations (twins together, combinations not held out) |
| Delimiter-scaling adaptation specified | Section 5.2 (factors 4 and 8, decoder layers 0 to 3) |
| Quadruple composition and polarity in the hybrid study | Section 3, Appendix B |
| Do first and last select the image, counterbalancing | new Section 5.5 (E019), Limitations |
| Release plan: splits, configurations, per-condition H, A, B | Limitations |

## Needs new experiments (nothing in the files answers it)
| Review request | Owner |
|---|---|
| Matrix-only against convolution-only rewind, with a matched boundary control | paper_v3 session (E021, dev files read "mixed") |
| Donor-state rescue with the question's attention to the first image blocked | paper_v3 session |
| Other ordinal expressions, a third image, text between the images | paper_v3 session (E021 has text passages) |
| ColorSwap interaction, pairing and strict accuracy on the 689 extracted pairs and the 311 fallback pairs | encoder experiments (user, v2 code) |
| Additive shared-patch rule or ConstraintBind-style comparator on the supported subset, matched comparison with ABE-CLIP and ConstraintBind on one backbone | encoder experiments (user) |
| Probes on held-out colour-shape combinations, rank sensitivity and uncertainty of the principal angles | encoder experiments (user) |
| Scaling beyond two objects (SABER, CompoSET) | future work |

The v2 numbers (joint selection, ColorSwap for CLIP) are not in the repo result files. Any rerun should write them there.
