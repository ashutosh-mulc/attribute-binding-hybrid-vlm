import Mathlib

/-!
# Can a state edit remove the leak and keep the separation? A first-order criterion

Edits `Δ` of the inherited state live in a real inner product space `G` (all layers, heads and buffers). To first
order, an edit changes the binding margin of the later image by `⟪a, Δ⟫` (the *leak functional*) and the order
sensitivity by `⟪c, Δ⟫` (the *separation functional*), where `a` and `c` are the gradients (restricted to the edits
considered).

* `effects_surjective_iff`: both effects can be set independently iff `a` and `c` are linearly independent; if
  `c = κ a`, every edit changes separation by exactly `κ` times what it changes the leak.
* `leakfree_gain_le`, `leakfree_gain_attained`, `norm_perp_eq_sin`: among edits of norm at most `R` that leave the
  binding margin unchanged, the largest change of separation is `R ‖c‖ sin θ`, where `θ` is the angle between `a`
  and `c`.
* `cancel_min_norm`, `cancel_edit`: the smallest edit cancelling a leak `ℓ` is `-(ℓ/‖a‖²) a`, and it changes
  separation by `-ℓ ⟪a, c⟫ / ‖a‖²`.
* `orthogonal_supports`: if the two gradients live in orthogonal sets of coordinates (for example in different
  layers), editing the coordinates of one leaves the other effect unchanged.
-/

open RealInnerProductSpace

namespace Decoupling

variable {G : Type*} [NormedAddCommGroup G] [InnerProductSpace ℝ G]

/-- The first-order effects of an edit on the binding margin and on order sensitivity. -/
def effects (a c : G) (Δ : G) : ℝ × ℝ := (⟪a, Δ⟫, ⟪c, Δ⟫)

/-- `c` minus its projection on `a` is orthogonal to `a`. -/
theorem inner_orth (a c : G) (ha : a ≠ 0) : ⟪a, c - (⟪a, c⟫ / ‖a‖ ^ 2) • a⟫ = 0 := by
  have hna : ‖a‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr ha)
  rw [inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq, div_mul_cancel₀ _ hna, sub_self]

/-- `c` meets `c` minus its projection on `a` in the squared norm of the latter. -/
theorem inner_orth_self (a c : G) (ha : a ≠ 0) :
    ⟪c, c - (⟪a, c⟫ / ‖a‖ ^ 2) • a⟫ = ‖c - (⟪a, c⟫ / ‖a‖ ^ 2) • a‖ ^ 2 := by
  have hna : ‖a‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr ha)
  rw [norm_sub_sq_real, inner_sub_right, real_inner_smul_right, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs,
    real_inner_self_eq_norm_sq, real_inner_comm a c]
  field_simp
  ring

/-- Both effects can be set independently iff the gradients are linearly independent. -/
theorem effects_surjective_iff (a c : G) :
    Function.Surjective (effects a c) ↔ LinearIndependent ℝ ![a, c] := by
  constructor
  · intro hs
    rw [LinearIndependent.pair_iff]
    intro s t hst
    obtain ⟨Δ, hΔ⟩ := hs (s, t)
    simp only [effects, Prod.mk.injEq] at hΔ
    obtain ⟨h1, h2⟩ := hΔ
    have h0 : ⟪s • a + t • c, Δ⟫ = 0 := by rw [hst, inner_zero_left]
    rw [inner_add_left, real_inner_smul_left, real_inner_smul_left, h1, h2] at h0
    constructor <;> nlinarith [mul_self_nonneg s, mul_self_nonneg t]
  · intro hli
    have ha : a ≠ 0 := by simpa using hli.ne_zero 0
    have hp : c - (⟪a, c⟫ / ‖a‖ ^ 2) • a ≠ 0 := by
      intro hp
      rw [LinearIndependent.pair_iff] at hli
      have := hli (-(⟪a, c⟫ / ‖a‖ ^ 2)) 1 (by
        rw [one_smul, neg_smul, neg_add_eq_sub]
        exact hp)
      exact one_ne_zero this.2
    rintro ⟨y₁, y₂⟩
    have hap := inner_orth a c ha
    have hcp := inner_orth_self a c ha
    set p := c - (⟪a, c⟫ / ‖a‖ ^ 2) • a
    have hna : ‖a‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr ha)
    have hnp : ‖p‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hp)
    refine ⟨(y₁ / ‖a‖ ^ 2) • a + ((y₂ - y₁ / ‖a‖ ^ 2 * ⟪a, c⟫) / ‖p‖ ^ 2) • p, ?_⟩
    simp only [effects, Prod.mk.injEq]
    rw [inner_add_right, inner_add_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq, hap, hcp,
      real_inner_comm a c]
    constructor
    · field_simp
      ring
    · field_simp
      ring

/-- Collinear gradients lock the two effects together. -/
theorem collinear_locked (a c : G) (κ : ℝ) (h : c = κ • a) (Δ : G) : ⟪c, Δ⟫ = κ * ⟪a, Δ⟫ := by
  rw [h, real_inner_smul_left]

/-- The part of `c` orthogonal to `a`. -/
noncomputable def perp (a c : G) : G := c - (⟪a, c⟫ / ‖a‖ ^ 2) • a

theorem inner_perp (a c : G) (ha : a ≠ 0) : ⟪a, perp a c⟫ = 0 := by
  exact inner_orth a c ha

theorem norm_perp_sq (a c : G) (ha : a ≠ 0) : ‖perp a c‖ ^ 2 = ‖c‖ ^ 2 - ⟪a, c⟫ ^ 2 / ‖a‖ ^ 2 := by
  have hna : ‖a‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr ha)
  unfold perp
  rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs,
    real_inner_comm a c]
  field_simp
  ring

/-- `c` meets its own orthogonal part in `‖perp a c‖²`. -/
theorem inner_perp_self (a c : G) (ha : a ≠ 0) : ⟪c, perp a c⟫ = ‖perp a c‖ ^ 2 := by
  exact inner_orth_self a c ha

/-- **When an edit can change one quantity and keep the other.** To first order, an edit that changes the leak (gradient
`a`) and leaves the binding margin (gradient `c`) unchanged exists if and only if `a` is not a multiple of `c`. The case
`c = 0` is included: then every edit keeps the margin, and one that changes the leak exists as soon as `a ≠ 0`. -/
theorem exists_selective_edit_iff (a c : G) :
    (∃ Δ : G, ⟪a, Δ⟫ ≠ 0 ∧ ⟪c, Δ⟫ = 0) ↔ ¬ ∃ κ : ℝ, a = κ • c := by
  constructor
  · rintro ⟨Δ, hne, h0⟩ ⟨κ, hκ⟩
    exact hne (by rw [collinear_locked c a κ hκ Δ, h0, mul_zero])
  · intro h
    by_cases hc : c = 0
    · refine ⟨a, ?_, by rw [hc, inner_zero_left]⟩
      intro haa
      exact h ⟨0, by rw [zero_smul]; exact inner_self_eq_zero.mp haa⟩
    · refine ⟨perp c a, ?_, inner_perp c a hc⟩
      rw [inner_perp_self c a hc]
      intro hz
      have hp : perp c a = 0 := norm_eq_zero.mp (pow_eq_zero_iff (two_ne_zero)|>.mp hz)
      exact h ⟨⟪c, a⟫ / ‖c‖ ^ 2, sub_eq_zero.mp hp⟩

theorem norm_perp_eq_sin (a c : G) (ha : a ≠ 0) :
    ‖perp a c‖ = ‖c‖ * Real.sin (InnerProductGeometry.angle a c) := by
  have hna : ‖a‖ ≠ 0 := norm_ne_zero_iff.mpr ha
  have hcos := InnerProductGeometry.cos_angle_mul_norm_mul_norm a c
  have hsin := InnerProductGeometry.sin_angle_nonneg a c
  have hsc := Real.sin_sq_add_cos_sq (InnerProductGeometry.angle a c)
  rw [← sq_eq_sq₀ (norm_nonneg _) (mul_nonneg (norm_nonneg _) hsin), norm_perp_sq a c ha, ← hcos]
  field_simp
  linear_combination (-‖c‖ ^ 2) * hsc

/-- A leak-free edit (one that leaves the binding margin unchanged) changes separation by at most `‖perp a c‖ ‖Δ‖`. -/
theorem leakfree_gain_le (a c Δ : G) (ha : a ≠ 0) (h0 : ⟪a, Δ⟫ = 0) : ⟪c, Δ⟫ ≤ ‖perp a c‖ * ‖Δ‖ := by
  -- `ha` is not needed: the bound holds for `a = 0` too (then `perp a c = c`).
  have _ := ha
  have hc : ⟪c, Δ⟫ = ⟪perp a c, Δ⟫ := by
    unfold perp
    rw [inner_sub_left, real_inner_smul_left, h0, mul_zero, sub_zero]
  rw [hc]
  exact real_inner_le_norm _ _

/-- ... and this is attained. -/
theorem leakfree_gain_attained (a c : G) (ha : a ≠ 0) (R : ℝ) (hR : 0 ≤ R) :
    ∃ Δ : G, ⟪a, Δ⟫ = 0 ∧ ‖Δ‖ ≤ R ∧ ⟪c, Δ⟫ = R * ‖perp a c‖ := by
  by_cases hp : perp a c = 0
  · refine ⟨0, inner_zero_right _, by simpa using hR, ?_⟩
    rw [hp, norm_zero, mul_zero, inner_zero_right]
  · have hpn : 0 < ‖perp a c‖ := norm_pos_iff.mpr hp
    refine ⟨(R / ‖perp a c‖) • perp a c, ?_, ?_, ?_⟩
    · rw [real_inner_smul_right, inner_perp a c ha, mul_zero]
    · rw [norm_smul, Real.norm_eq_abs, abs_div, abs_norm, abs_of_nonneg hR, div_mul_cancel₀ _ hpn.ne']
    · rw [real_inner_smul_right, inner_perp_self a c ha]
      field_simp

/-- Any edit that cancels a leak `ℓ` has norm at least `|ℓ| / ‖a‖`. -/
theorem cancel_min_norm (a : G) (ha : a ≠ 0) (ℓ : ℝ) (Δ : G) (hΔ : ⟪a, Δ⟫ = -ℓ) : |ℓ| / ‖a‖ ≤ ‖Δ‖ := by
  have hpos : 0 < ‖a‖ := norm_pos_iff.mpr ha
  rw [div_le_iff₀ hpos]
  have h := abs_real_inner_le_norm a Δ
  rw [hΔ, abs_neg] at h
  linarith [mul_comm ‖a‖ ‖Δ‖]

/-- The minimum-norm cancelling edit, and what it does to separation. -/
theorem cancel_edit (a c : G) (ha : a ≠ 0) (ℓ : ℝ) :
    ⟪a, -(ℓ / ‖a‖ ^ 2) • a⟫ = -ℓ ∧ ‖-(ℓ / ‖a‖ ^ 2) • a‖ = |ℓ| / ‖a‖ ∧
      ⟪c, -(ℓ / ‖a‖ ^ 2) • a⟫ = -ℓ * ⟪a, c⟫ / ‖a‖ ^ 2 := by
  have hna : ‖a‖ ≠ 0 := norm_ne_zero_iff.mpr ha
  refine ⟨?_, ?_, ?_⟩
  · rw [real_inner_smul_right, real_inner_self_eq_norm_sq]
    field_simp
  · rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_div, abs_of_nonneg (sq_nonneg ‖a‖)]
    field_simp
  · rw [real_inner_smul_right, real_inner_comm a c]
    ring

/-- **Orthogonal supports decouple.** If the leak gradient lies in a subspace `U` and an edit lies in `Uᗮ` (e.g. the
leak is carried by some layers and the edit touches only the others), the edit does not change the binding margin. -/
theorem orthogonal_supports (U : Submodule ℝ G) (a Δ : G) (ha : a ∈ U) (hΔ : Δ ∈ Uᗮ) : ⟪a, Δ⟫ = 0 := by
  exact Submodule.inner_right_of_mem_orthogonal ha hΔ

/-- **Rescaling one offset.** Along the line through an offset `D` (interpolating between the rewind, `t = 0`, and
the usual state, `t = 1`), both effects scale with `t`: their ratio cannot be changed by how much of `D` is kept. -/
theorem line_locked (a c D : G) (t : ℝ) : ⟪a, t • D⟫ * ⟪c, D⟫ = ⟪c, t • D⟫ * ⟪a, D⟫ := by
  rw [real_inner_smul_right, real_inner_smul_right]
  ring

end Decoupling
