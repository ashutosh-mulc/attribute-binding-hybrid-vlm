import Mathlib

/-!
# Softmax selection: how a content-free flag picks an image, and why extra tokens barely dilute

**Flag reader.** A query attends over two image blocks. Each token's logit is a content term plus a block term (the
query's alignment with a direction that the block's keys carry because of the state the block inherited: a *flag*).
The ratio of the attention mass on the two blocks is `exp(f₁ - f₂)` times the ratio of their content masses
(`flag_odds`). For twins whose content masses agree, the flags alone decide the odds: equal flags give odds 1
(no selection, `equal_flags_odds`), and exchanging the flags inverts the odds (`swap_flags_odds`).

**Dilution.** With `N` identical distractor tokens of logit `w` next to a target of logit `z` (and other mass `C`), the
target's attention weight is `p(N) = eᶻ / (eᶻ + N eʷ + C)`. Its elasticity in `N` is exactly minus the share of the
attention mass taken by the distractors (`dilution_elasticity`), so a measured log-log slope of `-0.08` means the
distractors take 8% of the mass: dilution is `1/N` only when distractors take all of it.
-/

open Real

namespace Selection

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- Attention mass of a block with content logits `c` and block term `f` (unnormalised; normalisers cancel in odds). -/
noncomputable def mass (c : ι → ℝ) (f : ℝ) : ℝ := ∑ i, exp (c i + f)

theorem mass_pos [Nonempty ι] (c : ι → ℝ) (f : ℝ) : 0 < mass c f := by
  exact Finset.sum_pos (fun i _ => exp_pos (c i + f)) Finset.univ_nonempty

/-- A common block term factors out of the mass. -/
theorem mass_eq (c : ι → ℝ) (f : ℝ) : mass c f = exp f * mass c 0 := by
  unfold mass
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [add_zero, exp_add, mul_comm]

/-- **Flag odds.** -/
theorem flag_odds (c₁ : ι → ℝ) (c₂ : κ → ℝ) (f₁ f₂ : ℝ) :
    mass c₁ f₁ / mass c₂ f₂ = exp (f₁ - f₂) * (mass c₁ 0 / mass c₂ 0) := by
  rw [mass_eq c₁ f₁, mass_eq c₂ f₂, exp_sub, div_mul_div_comm]

/-- Equal flags: the odds are the content odds (1 for blocks with equal content mass). -/
theorem equal_flags_odds (c₁ : ι → ℝ) (c₂ : κ → ℝ) (f : ℝ) :
    mass c₁ f / mass c₂ f = mass c₁ 0 / mass c₂ 0 := by
  rw [flag_odds, sub_self, exp_zero, one_mul]

/-- Exchanging the flags of two blocks with equal content mass inverts the odds. -/
theorem swap_flags_odds [Nonempty ι] [Nonempty κ] (c₁ : ι → ℝ) (c₂ : κ → ℝ) (hc : mass c₁ 0 = mass c₂ 0)
    (f₁ f₂ : ℝ) : mass c₁ f₂ / mass c₂ f₁ = (mass c₁ f₁ / mass c₂ f₂)⁻¹ := by
  rw [flag_odds c₁ c₂ f₂ f₁, flag_odds c₁ c₂ f₁ f₂, hc, div_self (mass_pos c₂ 0).ne', mul_one, mul_one,
    ← exp_neg, neg_sub]

/-- Target weight with `N` identical distractors. -/
noncomputable def weight (z w C N : ℝ) : ℝ := exp z / (exp z + N * exp w + C)

/-- **Dilution.** For `N ≥ 0`, `C ≥ 0`: `d log p / dN = -eʷ/(eᶻ + N eʷ + C)` (times `N`, the log-log elasticity
below). -/
theorem dilution_elasticity (z w C N : ℝ) (hC : 0 ≤ C) (hN : 0 ≤ N) :
    HasDerivAt (fun n => log (weight z w C n)) (-(exp w) / (exp z + N * exp w + C)) N := by
  have hD : 0 < exp z + N * exp w + C := by positivity
  have h1 : HasDerivAt (fun n => exp z + n * exp w + C) (exp w) N := by
    simpa using (((hasDerivAt_id N).mul_const (exp w)).const_add (exp z)).add_const C
  have h2 : HasDerivAt (fun n => weight z w C n)
      ((0 * (exp z + N * exp w + C) - exp z * exp w) / (exp z + N * exp w + C) ^ 2) N :=
    (hasDerivAt_const N (exp z)).div h1 hD.ne'
  have h3 := h2.log (by unfold weight; positivity)
  convert h3 using 1
  unfold weight
  field_simp
  ring

/-- **Log-log dilution elasticity.** `d log p / d log N` equals minus the distractors' share of the attention mass. -/
theorem dilution_log_elasticity (z w C N : ℝ) (hC : 0 ≤ C) (hN : 0 < N) :
    HasDerivAt (fun u => log (weight z w C (exp u))) (-(N * exp w) / (exp z + N * exp w + C)) (log N) := by
  have h1 : HasDerivAt (fun n => log (weight z w C n)) (-(exp w) / (exp z + N * exp w + C)) (exp (log N)) := by
    rw [exp_log hN]; exact dilution_elasticity z w C N hC hN.le
  have h2 := h1.comp (log N) (hasDerivAt_exp (log N))
  rw [exp_log hN] at h2
  convert h2 using 1
  · rfl
  · ring

/-- The distractors' share lies in `[0, 1)`: the log-log slope of dilution is never steeper than `-1`. -/
theorem share_mem (z w C N : ℝ) (hC : 0 ≤ C) (hN : 0 ≤ N) :
    0 ≤ N * exp w / (exp z + N * exp w + C) ∧ N * exp w / (exp z + N * exp w + C) < 1 := by
  have hD : 0 < exp z + N * exp w + C := by positivity
  refine ⟨div_nonneg (by positivity) hD.le, ?_⟩
  rw [div_lt_one hD]
  linarith [exp_pos z]

end Selection
