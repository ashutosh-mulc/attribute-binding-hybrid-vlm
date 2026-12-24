import Mathlib

/-!
# The swap quadruple: interaction, biases, margins and decisions

Two images (rows) are scored against two captions (columns), correct matches on the diagonal:
```
  | a  b |
  | c  d |
```
`H` is the interaction (the part of the scores that needs the assignment), `A` an image bias and `B` a caption bias.
A quadruple has correct *pairing* iff `H > 0`, both caption *choices* right iff `H > |B|`, and is *strictly* correct
(all four comparisons right) iff `H > max |A| |B|`.

For two images shown in both orders and a question about one of them ("the first image"), the rows are the two
orders. Then `H` is half the difference of the order effects on the two captions, so a model whose scores do not depend
on the order has `H = A = 0` and can be neither strictly correct nor correctly paired.
-/

noncomputable section

namespace Quadruple

/-- Interaction. -/
def H (a b c d : ℝ) : ℝ := (a - b - c + d) / 2
/-- Image bias. -/
def A (a b c d : ℝ) : ℝ := (a + b - c - d) / 2
/-- Caption bias. -/
def B (a b c d : ℝ) : ℝ := (a - b + c - d) / 2
/-- Mean score. -/
def M (a b c d : ℝ) : ℝ := (a + b + c + d) / 4

/-- All four comparisons right: each image prefers its caption, each caption prefers its image. -/
def Strict (a b c d : ℝ) : Prop := b < a ∧ c < d ∧ c < a ∧ b < d
/-- Both caption choices right. -/
def Choices (a b c d : ℝ) : Prop := b < a ∧ c < d
/-- Correct pairing: the correct assignment has the larger total score. -/
def Pairing (a b c d : ℝ) : Prop := 0 < H a b c d

/-- The four scores in terms of mean, interaction and biases. -/
theorem decomp (a b c d : ℝ) :
    a = M a b c d + (H a b c d + A a b c d + B a b c d) / 2 ∧
    b = M a b c d + (-H a b c d + A a b c d - B a b c d) / 2 ∧
    c = M a b c d + (-H a b c d - A a b c d + B a b c d) / 2 ∧
    d = M a b c d + (H a b c d - A a b c d - B a b c d) / 2 := by
  simp only [M, H, A, B]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> ring

/-- The four margins of a strict decision. -/
theorem margins (a b c d : ℝ) :
    a - b = H a b c d + B a b c d ∧ d - c = H a b c d - B a b c d ∧
    a - c = H a b c d + A a b c d ∧ d - b = H a b c d - A a b c d := by
  simp only [H, A, B]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> ring

/-- `H` is the mean of the four margins. -/
theorem H_eq_mean_margins (a b c d : ℝ) :
    H a b c d = ((a - b) + (d - c) + (a - c) + (d - b)) / 4 := by
  simp only [H]
  ring

/-- `min (x + y) (x - y) = x - |y|`. -/
theorem min_add_sub (x y : ℝ) : min (x + y) (x - y) = x - |y| := by
  rcases le_total 0 y with hy | hy
  · rw [abs_of_nonneg hy, min_eq_right (by linarith)]
  · rw [abs_of_nonpos hy, min_eq_left (by linarith)]
    ring

/-- The smallest margin is `H - max |A| |B|`. -/
theorem min_margins (a b c d : ℝ) :
    min (min (a - b) (d - c)) (min (a - c) (d - b)) = H a b c d - max |A a b c d| |B a b c d| := by
  obtain ⟨h1, h2, h3, h4⟩ := margins a b c d
  rw [h1, h2, h3, h4, min_add_sub, min_add_sub, min_sub_sub_left, max_comm]

theorem strict_iff (a b c d : ℝ) : Strict a b c d ↔ max |A a b c d| |B a b c d| < H a b c d := by
  obtain ⟨h1, h2, h3, h4⟩ := margins a b c d
  simp only [Strict, max_lt_iff, abs_lt]
  constructor
  · rintro ⟨g1, g2, g3, g4⟩
    refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> linarith
  · rintro ⟨⟨g1, g2⟩, g3, g4⟩
    refine ⟨?_, ?_, ?_, ?_⟩ <;> linarith

theorem choices_iff (a b c d : ℝ) : Choices a b c d ↔ |B a b c d| < H a b c d := by
  obtain ⟨h1, h2, -, -⟩ := margins a b c d
  simp only [Choices, abs_lt]
  constructor
  · rintro ⟨g1, g2⟩
    refine ⟨?_, ?_⟩ <;> linarith
  · rintro ⟨g1, g2⟩
    refine ⟨?_, ?_⟩ <;> linarith

theorem pairing_iff (a b c d : ℝ) : Pairing a b c d ↔ b + c < a + d := by
  simp only [Pairing, H]
  constructor <;> intro h <;> linarith

theorem Strict.choices {a b c d : ℝ} (h : Strict a b c d) : Choices a b c d := by
  exact ⟨h.1, h.2.1⟩

theorem Choices.pairing {a b c d : ℝ} (h : Choices a b c d) : Pairing a b c d := by
  obtain ⟨h1, h2⟩ := h
  simp only [Pairing, H]
  linarith

/-! ## Stability of decisions -/

/-- If no score moves by more than `η`, the interaction moves by at most `2η`. -/
theorem abs_H_sub_le {a b c d a' b' c' d' η : ℝ} (ha : |a' - a| ≤ η) (hb : |b' - b| ≤ η) (hc : |c' - c| ≤ η)
    (hd : |d' - d| ≤ η) : |H a' b' c' d' - H a b c d| ≤ 2 * η := by
  rw [abs_le] at ha hb hc hd ⊢
  simp only [H]
  constructor <;> linarith [ha.1, ha.2, hb.1, hb.2, hc.1, hc.2, hd.1, hd.2]

/-- **Decision stability radius.** A strictly correct quadruple stays strictly correct under any perturbation that
moves each score by less than half its smallest margin. -/
theorem strict_stable {a b c d a' b' c' d' η : ℝ} (ha : |a' - a| ≤ η) (hb : |b' - b| ≤ η) (hc : |c' - c| ≤ η)
    (hd : |d' - d| ≤ η) (hη : 2 * η < H a b c d - max |A a b c d| |B a b c d|) : Strict a' b' c' d' := by
  rw [← min_margins] at hη
  simp only [lt_min_iff] at hη
  obtain ⟨⟨g1, g2⟩, g3, g4⟩ := hη
  rw [abs_le] at ha hb hc hd
  refine ⟨?_, ?_, ?_, ?_⟩ <;> linarith [ha.1, ha.2, hb.1, hb.2, hc.1, hc.2, hd.1, hd.2]

/-- Conversely, a strict decision can only flip if some score moves by at least half the smallest margin. -/
theorem flip_needs_shift {a b c d a' b' c' d' : ℝ} (h : Strict a b c d) (h' : ¬ Strict a' b' c' d') :
    (H a b c d - max |A a b c d| |B a b c d|) / 2 ≤ max (max |a' - a| |b' - b|) (max |c' - c| |d' - d|) := by
  -- `h` is not needed: when the quadruple is not strict the left side is `≤ 0`.
  have _ := h
  rw [← not_lt]
  intro hlt
  apply h'
  refine strict_stable (η := max (max |a' - a| |b' - b|) (max |c' - c| |d' - d|)) ?_ ?_ ?_ ?_ (by linarith)
  · exact (le_max_left _ _).trans (le_max_left _ _)
  · exact (le_max_right _ _).trans (le_max_left _ _)
  · exact (le_max_left _ _).trans (le_max_right _ _)
  · exact (le_max_right _ _).trans (le_max_right _ _)

/-! ## Two images in two orders -/

section Order

variable {I C : Type*}

/-- The quadruple of an order question: `s u v c` is the score of caption `c` when image `u` is shown first and `v`
second; rows are the orders `(u, v)` and `(v, u)`, columns the captions `cu` (true of `u`) and `cv` (true of `v`).
For a question about the first image the correct matches are on the diagonal. -/
def orderQuad (s : I → I → C → ℝ) (u v : I) (cu cv : C) : ℝ × ℝ × ℝ × ℝ :=
  (s u v cu, s u v cv, s v u cu, s v u cv)

/-- The order effect on caption `c`: its score with `u` first minus its score with `v` first. -/
def orderEffect (s : I → I → C → ℝ) (u v : I) (c : C) : ℝ := s u v c - s v u c

/-- In an order quadruple, `H` is half the difference of the order effects on the two captions, and `A` half their
sum. -/
theorem order_H_A (s : I → I → C → ℝ) (u v : I) (cu cv : C) :
    H (s u v cu) (s u v cv) (s v u cu) (s v u cv) = (orderEffect s u v cu - orderEffect s u v cv) / 2 ∧
    A (s u v cu) (s u v cv) (s v u cu) (s v u cv) = (orderEffect s u v cu + orderEffect s u v cv) / 2 := by
  simp only [H, A, orderEffect]
  constructor <;> ring

/-- **Order-blind scores cannot answer an order question.** If the scores do not depend on the order of the two
images, the order quadruple has `H = A = 0`: it is neither strictly correct nor correctly paired. -/
theorem order_blind (s : I → I → C → ℝ) (hsym : ∀ u v c, s u v c = s v u c) (u v : I) (cu cv : C) :
    H (s u v cu) (s u v cv) (s v u cu) (s v u cv) = 0 ∧
    A (s u v cu) (s u v cv) (s v u cu) (s v u cv) = 0 ∧
    ¬ Strict (s u v cu) (s u v cv) (s v u cu) (s v u cv) ∧
    ¬ Pairing (s u v cu) (s u v cv) (s v u cu) (s v u cv) := by
  have h1 : s v u cu = s u v cu := hsym v u cu
  have h2 : s v u cv = s u v cv := hsym v u cv
  have hH : H (s u v cu) (s u v cv) (s v u cu) (s v u cv) = 0 := by
    simp only [H]
    rw [h1, h2]
    ring
  refine ⟨hH, ?_, ?_, ?_⟩
  · simp only [A]
    rw [h1, h2]
    ring
  · rintro ⟨-, -, h, -⟩
    rw [h1] at h
    exact lt_irrefl _ h
  · intro h
    rw [Pairing, hH] at h
    exact lt_irrefl _ h

/-- **Approximately order-blind.** If no order effect exceeds `ε`, then `|H| ≤ ε` and `|A| ≤ ε`; a strictly
correct order quadruple therefore needs an order effect larger than its caption bias. -/
theorem order_approx (s : I → I → C → ℝ) (u v : I) (cu cv : C) {ε : ℝ}
    (hu : |orderEffect s u v cu| ≤ ε) (hv : |orderEffect s u v cv| ≤ ε) :
    |H (s u v cu) (s u v cv) (s v u cu) (s v u cv)| ≤ ε ∧
    |A (s u v cu) (s u v cv) (s v u cu) (s v u cv)| ≤ ε ∧
    (Strict (s u v cu) (s u v cv) (s v u cu) (s v u cv) →
      |B (s u v cu) (s u v cv) (s v u cu) (s v u cv)| < ε) := by
  obtain ⟨hH, hA⟩ := order_H_A s u v cu cv
  rw [abs_le] at hu hv
  have hH' : |H (s u v cu) (s u v cv) (s v u cu) (s v u cv)| ≤ ε := by
    rw [hH, abs_le]
    constructor <;> linarith [hu.1, hu.2, hv.1, hv.2]
  refine ⟨hH', ?_, ?_⟩
  · rw [hA, abs_le]
    constructor <;> linarith [hu.1, hu.2, hv.1, hv.2]
  · intro hS
    rw [strict_iff, max_lt_iff] at hS
    exact lt_of_lt_of_le hS.2 ((le_abs_self _).trans hH')

/-- **Mirror.** If one configuration `s'` gives each order the scores another configuration `s` gives the opposite
order, its order quadruple has opposite `H` and `A` and the same `B`. -/
theorem mirror_quad (s s' : I → I → C → ℝ) (hm : ∀ u v c, s' u v c = s v u c) (u v : I) (cu cv : C) :
    H (s' u v cu) (s' u v cv) (s' v u cu) (s' v u cv) = - H (s u v cu) (s u v cv) (s v u cu) (s v u cv) ∧
    A (s' u v cu) (s' u v cv) (s' v u cu) (s' v u cv) = - A (s u v cu) (s u v cv) (s v u cu) (s v u cv) ∧
    B (s' u v cu) (s' u v cv) (s' v u cu) (s' v u cv) = B (s u v cu) (s u v cv) (s v u cu) (s v u cv) := by
  simp only [H, A, B, hm]
  refine ⟨?_, ?_, ?_⟩ <;> ring

end Order

end Quadruple

end
