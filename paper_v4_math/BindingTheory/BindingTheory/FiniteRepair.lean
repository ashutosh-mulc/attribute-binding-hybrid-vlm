import BindingTheory.Repair

/-!
# From a first-order repair to a finite edit

`Repair.lean` decides when a *direction* exists that reduces harm to first order and loses no kept quantity to first
order. An edit of a network is finite. This file bounds what a finite step along such a direction does when the
quantities have bounded curvature along it.

* `quadratic_lower_bound`: if the slope of `φ` on `[0, 1]` falls by at most `L t` after a step `t`, then
  `φ 0 + a t - L t² / 2 ≤ φ t`, where `a` is a lower bound on the slope at `0`.
* `finite_step`: along a repair direction the harm reduction gains at least `a t - L t² / 2`, and every kept quantity
  loses at most `M t² / 2`. The gain is of first order in the step and the loss of second order.
* `exchange_rate`: for `0 < t ≤ a / L` (and `t ≤ 1`), the gain is at least `a t / 2` and each loss is at most `M t / a`
  times the gain. Small enough edits are therefore repairs at any prescribed exchange rate, and large ones need not be.
* `finite_repair_or_certificate`: for differentiable quantities on `ℝⁿ` whose slopes along every direction are
  Lipschitz, either a certificate rules out every first-order repair, or for every exchange rate `ε > 0` there is an edit
  that strictly reduces harm and costs each kept quantity at most `ε` times the reduction.
-/

open Finset Set

noncomputable section

namespace Repair

/-! ## One direction -/

/-- **Quadratic lower bound along a segment.** -/
theorem quadratic_lower_bound {φ φ' : ℝ → ℝ} {a L : ℝ}
    (hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt φ (φ' t) t) (hs : ∀ t ∈ Icc (0 : ℝ) 1, a - L * t ≤ φ' t)
    {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) : φ 0 + a * t - L * t ^ 2 / 2 ≤ φ t := by
  have hψ : ∀ s ∈ Icc (0 : ℝ) 1,
      HasDerivAt (fun s => φ s - (a * s - L * s ^ 2 / 2)) (φ' s - (a - L * s)) s := by
    intro s hs'
    have h1 : HasDerivAt (fun s : ℝ => a * s - L * s ^ 2 / 2) (a - L * s) s := by
      have h2 : HasDerivAt (fun s : ℝ => a * s) a s := by simpa using (hasDerivAt_id s).const_mul a
      have h3 : HasDerivAt (fun s : ℝ => L * s ^ 2 / 2) (L * s) s := by
        have h4 := ((hasDerivAt_pow 2 s).const_mul L).div_const 2
        have e : L * ((2 : ℕ) * s ^ (2 - 1)) / 2 = L * s := by norm_num; ring
        rw [e] at h4
        exact h4
      exact h2.sub h3
    exact (hd s hs').sub h1
  have hmono : MonotoneOn (fun s => φ s - (a * s - L * s ^ 2 / 2)) (Icc 0 1) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc 0 1)
    · exact fun s hs' => (hψ s hs').continuousAt.continuousWithinAt
    · intro s hs'
      rw [interior_Icc] at hs'
      exact (hψ s (Ioo_subset_Icc_self hs')).differentiableAt.differentiableWithinAt
    · intro s hs'
      rw [interior_Icc] at hs'
      rw [(hψ s (Ioo_subset_Icc_self hs')).deriv]
      linarith [hs s (Ioo_subset_Icc_self hs')]
  have h := hmono (left_mem_Icc.mpr zero_le_one) ht ht.1
  simp only [mul_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div, sub_zero] at h
  linarith

/-- **What a finite step does.** `h` is the harm reduction along the direction and `k j` the kept quantities. If `h`
starts with slope at least `a` and each `k j` with slope at least `0`, and the slopes fall by at most `L t` and `M t`,
then after a step `t` the harm reduction has grown by at least `a t - L t² / 2` and each kept quantity has fallen by at
most `M t² / 2`. -/
theorem finite_step {J : Type*} {h h' : ℝ → ℝ} {k k' : J → ℝ → ℝ} {a L M : ℝ}
    (hh : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt h (h' t) t) (hk : ∀ j, ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (k j) (k' j t) t)
    (hhs : ∀ t ∈ Icc (0 : ℝ) 1, a - L * t ≤ h' t) (hks : ∀ j, ∀ t ∈ Icc (0 : ℝ) 1, -(M * t) ≤ k' j t)
    {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) :
    a * t - L * t ^ 2 / 2 ≤ h t - h 0 ∧ ∀ j, k j 0 - k j t ≤ M * t ^ 2 / 2 := by
  refine ⟨by linarith [quadratic_lower_bound hh hhs ht], fun j => ?_⟩
  have := quadratic_lower_bound (a := 0) (L := M) (hk j) (fun s hs => by linarith [hks j s hs]) ht
  linarith

/-- **The exchange rate of a small edit.** Under the assumptions of `finite_step` with `a > 0`, every step
`0 < t ≤ 1` with `L t ≤ a` gains at least `a t / 2 > 0`, and costs each kept quantity at most `M t / a` times the gain.
Halving the step halves the bound on the cost per unit of harm removed. -/
theorem exchange_rate {J : Type*} {h h' : ℝ → ℝ} {k k' : J → ℝ → ℝ} {a L M : ℝ} (ha : 0 < a) (hM : 0 ≤ M)
    (hh : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt h (h' t) t) (hk : ∀ j, ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (k j) (k' j t) t)
    (hhs : ∀ t ∈ Icc (0 : ℝ) 1, a - L * t ≤ h' t) (hks : ∀ j, ∀ t ∈ Icc (0 : ℝ) 1, -(M * t) ≤ k' j t)
    {t : ℝ} (ht0 : 0 < t) (ht1 : t ≤ 1) (htL : L * t ≤ a) :
    a * t / 2 ≤ h t - h 0 ∧ ∀ j, k j 0 - k j t ≤ M * t / a * (h t - h 0) := by
  obtain ⟨h1, h2⟩ := finite_step hh hk hhs hks ⟨ht0.le, ht1⟩
  have hgain : a * t / 2 ≤ h t - h 0 := by nlinarith [mul_le_mul_of_nonneg_right htL ht0.le]
  refine ⟨hgain, fun j => (h2 j).trans ?_⟩
  have hc : 0 ≤ M * t / a := by positivity
  calc M * t ^ 2 / 2 = M * t / a * (a * t / 2) := by field_simp
    _ ≤ M * t / a * (h t - h 0) := mul_le_mul_of_nonneg_left hgain hc

/-! ## The dichotomy for finite edits -/

/-- **Either a certificate, or a finite repair at any exchange rate.** Let the harm reduction `F` and the kept
quantities `K j` be functions of `n` intervention strengths, with partial derivatives `g x i` and `C x j i` that are
Lipschitz along every ray from `0` (`hgL`, `hCL`). Then at least one of two things holds at the unedited network: prices
`μ ≥ 0` certify that no first-order repair exists, or there is a direction `δ ≥ 0` such that for every `ε > 0` some
finite step `t` strictly reduces harm and costs every kept quantity at most `ε` times the reduction. -/
theorem finite_repair_or_certificate {n m : ℕ} (F : (Fin n → ℝ) → ℝ) (K : Fin m → (Fin n → ℝ) → ℝ)
    (g : (Fin n → ℝ) → Fin n → ℝ) (C : (Fin n → ℝ) → Fin m → Fin n → ℝ)
    (hF : ∀ (δ : Fin n → ℝ) (t : ℝ), HasDerivAt (fun s : ℝ => F (s • δ)) (∑ i, g (t • δ) i * δ i) t)
    (hK : ∀ j (δ : Fin n → ℝ) (t : ℝ), HasDerivAt (fun s : ℝ => K j (s • δ)) (∑ i, C (t • δ) j i * δ i) t)
    (hgL : ∀ δ : Fin n → ℝ, ∃ L, ∀ t ∈ Icc (0 : ℝ) 1, |∑ i, g (t • δ) i * δ i - ∑ i, g 0 i * δ i| ≤ L * t)
    (hCL : ∀ δ : Fin n → ℝ, ∃ M, ∀ j, ∀ t ∈ Icc (0 : ℝ) 1,
      |∑ i, C (t • δ) j i * δ i - ∑ i, C 0 j i * δ i| ≤ M * t) :
    (∃ μ, Certificate (g 0) (C 0) μ) ∨
      ∃ δ : Fin n → ℝ, (∀ i, 0 ≤ δ i) ∧ ∀ ε : ℝ, 0 < ε → ∃ t : ℝ, 0 < t ∧ t ≤ 1 ∧ F 0 < F (t • δ) ∧
        ∀ j, K j 0 - K j (t • δ) ≤ ε * (F (t • δ) - F 0) := by
  by_cases hc : ∃ μ, Certificate (g 0) (C 0) μ
  · exact Or.inl hc
  right
  obtain ⟨δ, hδ0, hδC, hδg⟩ := (repair_alternative (g 0) (C 0)).mpr hc
  refine ⟨δ, hδ0, fun ε hε => ?_⟩
  obtain ⟨L₀, hL₀⟩ := hgL δ
  obtain ⟨M₀, hM₀⟩ := hCL δ
  set a := ∑ i, g 0 i * δ i with ha
  -- enlarge the constants so that they are positive
  set L := max L₀ 1 with hL
  set M := max M₀ 1 with hM
  have hL1 : 0 < L := lt_of_lt_of_le one_pos (le_max_right _ _)
  have hM1 : 0 < M := lt_of_lt_of_le one_pos (le_max_right _ _)
  set t := min 1 (min (a / L) (ε * a / M)) with ht
  have ht0 : 0 < t := by
    refine lt_min one_pos (lt_min (div_pos hδg hL1) (div_pos (mul_pos hε hδg) hM1))
  have ht1 : t ≤ 1 := min_le_left _ _
  have htL : L * t ≤ a := by
    have : t ≤ a / L := (min_le_right _ _).trans (min_le_left _ _)
    calc L * t ≤ L * (a / L) := mul_le_mul_of_nonneg_left this hL1.le
      _ = a := by field_simp
  have htM : M * t / a ≤ ε := by
    have : t ≤ ε * a / M := (min_le_right _ _).trans (min_le_right _ _)
    rw [div_le_iff₀ hδg]
    calc M * t ≤ M * (ε * a / M) := mul_le_mul_of_nonneg_left this hM1.le
      _ = ε * a := by field_simp
  have key := exchange_rate (J := Fin m) (h := fun s => F (s • δ)) (h' := fun s => ∑ i, g (s • δ) i * δ i)
    (k := fun j s => K j (s • δ)) (k' := fun j s => ∑ i, C (s • δ) j i * δ i) (L := L) (M := M) hδg hM1.le
    (fun s _ => hF δ s) (fun j s _ => hK j δ s)
    (fun s hs => by
      have h1 := (abs_le.mp (hL₀ s hs)).1
      have h2 : L₀ * s ≤ L * s := mul_le_mul_of_nonneg_right (le_max_left _ _) hs.1
      linarith)
    (fun j s hs => by
      have h1 := (abs_le.mp (hM₀ j s hs)).1
      have h2 : M₀ * s ≤ M * s := mul_le_mul_of_nonneg_right (le_max_left _ _) hs.1
      linarith [hδC j])
    ht0 ht1 htL
  simp only [zero_smul] at key
  have hpos : 0 < F (t • δ) - F 0 := lt_of_lt_of_le (by positivity) key.1
  refine ⟨t, ht0, ht1, by linarith, fun j => (key.2 j).trans ?_⟩
  exact mul_le_mul_of_nonneg_right htM hpos.le

end Repair
