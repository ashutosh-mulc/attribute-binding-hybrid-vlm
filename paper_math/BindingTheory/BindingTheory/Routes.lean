import Mathlib

/-!
# Routes, recovery and order selection: exact bookkeeping of the intervention results

* **Recovery.** `H₀` (no earlier image), `H₁` (with it), `H_R` (with it and an intervention). The recovery
  `ρ = (H_R - H₁)/(H₀ - H₁)` overshoots 1 exactly when what remains after the intervention, `H_R - H₀`, has the sign
  opposite to the total effect `H₁ - H₀` (`one_lt_recovery_iff`).
* **Two routes.** With two routes that can each be open or closed (the inherited state and the question's attention
  to the earlier image), `v s q` is the mean interaction. The Shapley split of the total effect assigns each route its
  main effect plus half the interaction, and the two shares add up to the total (`shapley_efficiency`).
* **Order selection.** `mf` and `ml` are the correct-answer margins (`H`) of the question about the first image (twin
  second) and about the last image (twin first). Their half-difference `b` is a primacy bias, their half-sum `δ` the
  part that follows the word. Both questions are answered right iff `δ > |b|` (`both_correct_iff`).
-/

noncomputable section

namespace Routes

/-- Recovery of an intervention. -/
def recovery (H₀ H₁ HR : ℝ) : ℝ := (HR - H₁) / (H₀ - H₁)

theorem total_effect (H₀ H₁ HR : ℝ) : H₁ - H₀ = (H₁ - HR) + (HR - H₀) := by
  ring

theorem recovery_eq (H₀ H₁ HR : ℝ) (h : H₀ ≠ H₁) :
    recovery H₀ H₁ HR = (H₁ - HR) / ((H₁ - HR) + (HR - H₀)) := by
  have h1 : H₀ - H₁ ≠ 0 := sub_ne_zero.mpr h
  have h2 : (H₁ - HR) + (HR - H₀) ≠ 0 := by
    rw [show (H₁ - HR) + (HR - H₀) = -(H₀ - H₁) by ring]
    exact neg_ne_zero.mpr h1
  rw [recovery, div_eq_div_iff h1 h2]
  ring

theorem recovery_eq_one_iff (H₀ H₁ HR : ℝ) (h : H₀ ≠ H₁) : recovery H₀ H₁ HR = 1 ↔ HR = H₀ := by
  rw [recovery, div_eq_one_iff_eq (sub_ne_zero.mpr h)]
  constructor <;> intro h' <;> linarith

/-- Recovery overshoots iff the remaining effect opposes the total effect. -/
theorem one_lt_recovery_iff (H₀ H₁ HR : ℝ) (h : H₀ ≠ H₁) :
    1 < recovery H₀ H₁ HR ↔ (HR - H₀) * (H₁ - H₀) < 0 := by
  rw [recovery, mul_neg_iff]
  rcases lt_or_gt_of_ne h with hlt | hgt
  · rw [one_lt_div_of_neg (sub_neg.mpr hlt)]
    constructor
    · intro h'
      right
      constructor <;> linarith
    · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩) <;> linarith
  · rw [one_lt_div (sub_pos.mpr hgt)]
    constructor
    · intro h'
      left
      constructor <;> linarith
    · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩) <;> linarith

/-- Shapley share of route 1 (`v true _` = route 1 open). -/
def shapley₁ (v : Bool → Bool → ℝ) : ℝ :=
  ((v true false - v false false) + (v true true - v false true)) / 2

/-- Shapley share of route 2. -/
def shapley₂ (v : Bool → Bool → ℝ) : ℝ :=
  ((v false true - v false false) + (v true true - v true false)) / 2

/-- Interaction of the two routes. -/
def interaction (v : Bool → Bool → ℝ) : ℝ := v true true - v true false - v false true + v false false

theorem shapley_efficiency (v : Bool → Bool → ℝ) :
    shapley₁ v + shapley₂ v = v true true - v false false := by
  simp only [shapley₁, shapley₂]
  ring

theorem shapley₁_eq (v : Bool → Bool → ℝ) :
    shapley₁ v = (v true false - v false false) + interaction v / 2 := by
  simp only [shapley₁, interaction]
  ring

theorem shapley₂_eq (v : Bool → Bool → ℝ) :
    shapley₂ v = (v false true - v false false) + interaction v / 2 := by
  simp only [shapley₂, interaction]
  ring

/-- Primacy bias. -/
def bias (mf ml : ℝ) : ℝ := (mf - ml) / 2
/-- Order sensitivity. -/
def sens (mf ml : ℝ) : ℝ := (mf + ml) / 2

theorem margins_eq (mf ml : ℝ) : mf = sens mf ml + bias mf ml ∧ ml = sens mf ml - bias mf ml := by
  simp only [sens, bias]
  constructor <;> ring

theorem both_correct_iff (mf ml : ℝ) : (0 < mf ∧ 0 < ml) ↔ |bias mf ml| < sens mf ml := by
  simp only [bias, sens, abs_lt]
  constructor
  · rintro ⟨h1, h2⟩
    constructor <;> linarith
  · rintro ⟨h1, h2⟩
    constructor <;> linarith

/-- A model whose margins do not follow the word (`δ = 0`) cannot answer both questions. -/
theorem not_both_of_sens_eq_zero (mf ml : ℝ) (h : sens mf ml = 0) : ¬ (0 < mf ∧ 0 < ml) := by
  rintro ⟨h1, h2⟩
  simp only [sens] at h
  linarith

end Routes

end
