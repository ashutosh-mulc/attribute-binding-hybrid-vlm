# Edits to the sections I could not see

## Abstract (add before the last sentence)
We also give a linear account of this state: an image can overwrite the state it inherits only along the span of its own keys, a rewind identity separates the state route from the others, and the order-selection margin splits into a primacy bias and an order sensitivity that the state carries entirely. Whether leakage can be removed without removing separation reduces to the angle between two gradients on the state, which we define and prove a criterion for.

## Introduction (add as a fifth bullet)
- **Theory.** The state's effect is linear in what an image writes (Lemma 1), an image cannot erase the state outside the span of its keys (Lemma 2), and leakage and separation are decoupled iff the gradients of the binding margin and of the order sensitivity are not collinear on the offsets images produce (Theorem 1).

## Conclusion (replace the last two sentences)
The obvious remedy, resetting the state at image boundaries, removes the part of the state that carries order, and the theory says why: both effects are first-order functionals of the same offset, and a leak-free edit keeps only a fraction sin(theta) of the order sensitivity, where theta is the angle between the two gradients. Measuring theta is the next step.

## Limitations (add)
Section 6 is exact for a linear model of the state and first-order for the full network. Tables 5 and 6 reuse Table 4's pooled margins; per-scene scores should replace them. P1-P4 are untested.

## Things to fix in the files I wrote
- `theory.tex` refers to `tab:main` (your Table 3) and `tab:twin` (your Table 4). Rename to match your labels.
- Fill the `\todo{}` in section 6.1 with d_k and the range of alpha_t from the model configs.
- Section numbers (S5.3, S5.4, S3.1) are written as literal text; check them after reordering.
