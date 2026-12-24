import BindingTheory.Quadruple
import BindingTheory.Hybrid.Layout
import BindingTheory.Hybrid.Donor

/-!
# From hidden states to decisions: the twin quadruples of the experiments

A score is any readout `r` of the last question token's final hidden state; the question for caption `c` is the
input `q c` of the question block. With twin images `u`, `v` shown in both orders, the order quadruple of
`Quadruple` is then determined by the hybrid model, and the wiring theorems of `Hybrid.Layout` and `Hybrid.Donor`
become statements about `H`, `A`, `B` and the decisions:

* `closed_order_blind`: every channel closed (rewind at the second image and at the question, image mask, tied
  positions) gives `H = A = 0`: the decision cannot be strict, nor even correctly paired. (Experiment T1.0.)
* `slot_free_order_blind`: the same conclusion whenever the image representations do not depend on their slot.
* `donor_mirror`: giving the inherited image state to the first image instead of the second negates `H` and `A`
  and keeps `B` (experiment E015, prediction 6).
* `equal_start_order_blind`: two images that start from the same state (both clean, or both from one donor) are
  order-blind.
-/

namespace Twin

open Hybrid Quadruple

section Layout

variable {Hd Pos S C : Type*} {p x z : ℕ}

/-- The score of caption `c` for images `u` (first) and `v` (second) under the wiring `iv`. -/
def score (iv : Iv) (ls : List (Layer Hd Pos S)) (pos : Tok p x x z → Pos) (pre : Fin (p + 1) → Hd)
    (q : C → Fin (z + 1) → Hd) (r : Hd → ℝ) (u v : Fin (x + 1) → Hd) (c : C) : ℝ :=
  r (forward (Tok.wiring iv pos) ls (Tok.assemble pre u v (q c)) (.Z (Fin.last z)))

/-- **All channels closed ⇒ order-blind.** -/
theorem closed_order_blind (ls : List (Layer Hd Pos S)) (pos : Tok p x x z → Pos)
    (htie : ∀ i, pos (.Y i) = pos (.X i)) (pre : Fin (p + 1) → Hd) (q : C → Fin (z + 1) → Hd) (r : Hd → ℝ)
    (u v : Fin (x + 1) → Hd) (cu cv : C) :
    let s := score { rewindY := true, rewindZ := true, imageMask := true } ls pos pre q r
    Quadruple.H (s u v cu) (s u v cv) (s v u cu) (s v u cv) = 0 ∧
    Quadruple.A (s u v cu) (s u v cv) (s v u cu) (s v u cv) = 0 ∧
    ¬ Strict (s u v cu) (s u v cv) (s v u cu) (s v u cv) ∧
    ¬ Pairing (s u v cu) (s u v cv) (s v u cu) (s v u cv) := by
  intro s
  apply order_blind
  intro u' v' c
  simp only [s, score]
  rw [← Tok.assemble_comp_swapXY]
  exact congrArg r (order_symmetry ls _ pos htie _)

/-- **Slot-free images ⇒ order-blind** (question rewound and unmasked, positions tied). -/
theorem slot_free_order_blind (ls : List (Layer Hd Pos S)) (iv : Iv) (hz : iv.rewindZ = true)
    (hq : iv.questionMask = false) (pos : Tok p x x z → Pos) (htie : ∀ i, pos (.Y i) = pos (.X i))
    (pre : Fin (p + 1) → Hd) (q : C → Fin (z + 1) → Hd) (r : Hd → ℝ)
    (hslot : ∀ (u v : Fin (x + 1) → Hd) (c : C), ∀ k ≤ ls.length, ∀ i : Fin (x + 1),
      forward (Tok.wiring iv pos) (ls.take k) (Tok.assemble pre u v (q c)) (.Y i) =
          forward (Tok.wiring iv pos) (ls.take k) (Tok.assemble pre u v (q c) ∘ Tok.swapXY) (.X i) ∧
        forward (Tok.wiring iv pos) (ls.take k) (Tok.assemble pre u v (q c)) (.X i) =
          forward (Tok.wiring iv pos) (ls.take k) (Tok.assemble pre u v (q c) ∘ Tok.swapXY) (.Y i))
    (u v : Fin (x + 1) → Hd) (cu cv : C) :
    let s := score iv ls pos pre q r
    Quadruple.H (s u v cu) (s u v cv) (s v u cu) (s v u cv) = 0 ∧
    Quadruple.A (s u v cu) (s u v cv) (s v u cu) (s v u cv) = 0 ∧
    ¬ Strict (s u v cu) (s u v cv) (s v u cu) (s v u cv) ∧
    ¬ Pairing (s u v cu) (s u v cv) (s v u cu) (s v u cv) := by
  intro s
  apply order_blind
  intro u' v' c
  simp only [s, score]
  rw [← Tok.assemble_comp_swapXY]
  exact congrArg r (order_symmetry_of_slot_free ls iv hz hq _ pos htie (hslot v' u' c) _)

end Layout

section Donor

variable {Hd Pos S C : Type*} {p o x z : ℕ}

/-- The score of caption `c` when the first image starts per `sx` and the second per `sy`. -/
def dscore (sx sy : Start) (ls : List (Layer Hd Pos S)) (pos : Tok5 p o x z → Pos) (pre : Fin (p + 1) → Hd)
    (don : Fin (o + 1) → Hd) (q : C → Fin (z + 1) → Hd) (r : Hd → ℝ) (u v : Fin (x + 1) → Hd) (c : C) : ℝ :=
  r (forward (Tok5.wiring sx sy pos) ls (Tok5.assemble pre don u v (q c)) (.Z (Fin.last z)))

/-- **Mirror.** "swap" (first image inherits the donor's state, second rewound) has the negated `H` and `A`, and the
same `B`, as "sw_other" (first clean, second inherits the donor's state). -/
theorem donor_mirror (ls : List (Layer Hd Pos S)) (pos : Tok5 p o x z → Pos) (htie : ∀ i, pos (.Y i) = pos (.X i))
    (pre : Fin (p + 1) → Hd) (don : Fin (o + 1) → Hd) (q : C → Fin (z + 1) → Hd) (r : Hd → ℝ)
    (u v : Fin (x + 1) → Hd) (cu cv : C) :
    let sw := dscore .donor .clean ls pos pre don q r
    let so := dscore .clean .donor ls pos pre don q r
    Quadruple.H (sw u v cu) (sw u v cv) (sw v u cu) (sw v u cv) =
        - Quadruple.H (so u v cu) (so u v cv) (so v u cu) (so v u cv) ∧
    Quadruple.A (sw u v cu) (sw u v cv) (sw v u cu) (sw v u cv) =
        - Quadruple.A (so u v cu) (so u v cv) (so v u cu) (so v u cv) ∧
    Quadruple.B (sw u v cu) (sw u v cv) (sw v u cu) (sw v u cv) =
        Quadruple.B (so u v cu) (so u v cv) (so v u cu) (so v u cv) := by
  intro sw so
  apply mirror_quad
  intro u' v' c
  simp only [sw, so, dscore]
  exact congrArg r (mirror ls pre don v' u' (q c) pos htie _)

/-- **Equal starts ⇒ order-blind.** -/
theorem equal_start_order_blind (st : Start) (hst : st ≠ .chain) (ls : List (Layer Hd Pos S))
    (pos : Tok5 p o x z → Pos) (htie : ∀ i, pos (.Y i) = pos (.X i)) (pre : Fin (p + 1) → Hd)
    (don : Fin (o + 1) → Hd) (q : C → Fin (z + 1) → Hd) (r : Hd → ℝ) (u v : Fin (x + 1) → Hd) (cu cv : C) :
    let s := dscore st st ls pos pre don q r
    Quadruple.H (s u v cu) (s u v cv) (s v u cu) (s v u cv) = 0 ∧
    Quadruple.A (s u v cu) (s u v cv) (s v u cu) (s v u cv) = 0 ∧
    ¬ Strict (s u v cu) (s u v cv) (s v u cu) (s v u cv) ∧
    ¬ Pairing (s u v cu) (s u v cv) (s v u cu) (s v u cv) := by
  intro s
  apply order_blind
  intro u' v' c
  simp only [s, dscore]
  exact congrArg r (equal_start_symmetric st hst ls pre don v' u' (q c) pos htie _)

end Donor

end Twin
