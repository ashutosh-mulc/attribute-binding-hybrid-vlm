import Mathlib

/-!
# Is there a first-order repair? A theorem of alternatives

A candidate repair moves a vector of nonnegative intervention strengths `δ` (for instance how much of each early layer
to rewind, or how strongly to steer along each direction). To first order,

* the harm reduction changes by `∑ i, g i * δ i` (`g` is its gradient), and
* each quantity that must not get worse (ordinal binding, first-image accuracy, …) changes by
  `∑ i, C j i * δ i` (`C j` is the gradient of quantity `j`).

A **first-order repair** (`Improving`) is a direction `δ ≥ 0` that strictly reduces harm and does not decrease any of
the kept quantities. A **certificate** (`Certificate`) is a vector of nonnegative prices `μ` with
`g + Cᵀ μ ≤ 0` coordinatewise: every unit of harm reduction any single intervention buys is paid for by a
`μ`-weighted loss in the kept quantities.

The main theorem (`repair_alternative`) is a Farkas–Gale theorem of alternatives: **exactly one of the two exists.** So
a claim "no first-order repair exists" can be made checkable: exhibit `μ`. Conversely, if no `μ` exists, a repair
direction exists, and the proof constructs one.

The proof is self-contained and purely algebraic: Farkas' lemma for finitely generated cones (`farkas`) is proved by
induction on the number of generators, projecting the generators onto the hyperplane of the previous separating
functional, so no closedness argument is needed. The kept-quantity gradients `C j` and the coordinate vectors `e i`
(which encode `δ ≥ 0`) together generate the cone.
-/

open Finset

noncomputable section

namespace Repair

/-! ## Farkas' lemma for finitely generated cones -/

section Farkas

variable {ι κ : Type*} [Fintype κ]

/-- `b` is a nonnegative combination of the vectors `a l` with `l ∈ s` (it lies in the cone they generate). -/
def InCone (a : ι → κ → ℝ) (s : Finset ι) (b : κ → ℝ) : Prop :=
  ∃ c : ι → ℝ, (∀ l ∈ s, 0 ≤ c l) ∧ b = ∑ l ∈ s, c l • a l

theorem dotProduct_self_pos {b : κ → ℝ} (hb : b ≠ 0) : 0 < b ⬝ᵥ b := by
  have hnn : 0 ≤ b ⬝ᵥ b := sum_nonneg fun i _ => mul_self_nonneg (b i)
  exact lt_of_le_of_ne hnn fun h => hb (dotProduct_self_eq_zero.1 h.symm)

/-- **Farkas' lemma (finitely generated cones).** If `b` is not a nonnegative combination of the vectors `a l`
(`l ∈ s`), there is a functional `y` that is nonnegative on every generator and negative on `b`: a hyperplane
separates `b` from the cone. Proved by induction on the number of generators. -/
theorem farkas [DecidableEq ι] (s : Finset ι) :
    ∀ (a : ι → κ → ℝ) (b : κ → ℝ), ¬ InCone a s b →
      ∃ y : κ → ℝ, (∀ l ∈ s, 0 ≤ y ⬝ᵥ a l) ∧ y ⬝ᵥ b < 0 := by
  induction s using Finset.induction_on with
  | empty =>
    intro a b hb
    have hb0 : b ≠ 0 := fun h => hb ⟨0, by simp, by simp [h]⟩
    refine ⟨-b, by simp, ?_⟩
    rw [neg_dotProduct, neg_lt_zero]
    exact dotProduct_self_pos hb0
  | insert t s ht ih =>
    intro a b hb
    -- `b` is not in the smaller cone either
    have hb' : ¬ InCone a s b := by
      rintro ⟨c, hc, rfl⟩
      refine hb ⟨fun l => if l = t then 0 else c l, ?_, ?_⟩
      · intro l hl
        dsimp only
        split_ifs with h
        · exact le_rfl
        · exact hc l ((mem_insert.1 hl).resolve_left h)
      · rw [sum_insert ht]
        dsimp only
        rw [ite_eq_left rfl, zero_smul, zero_add]
        refine sum_congr rfl fun l hl => ?_
        rw [ite_eq_right fun (h : l = t) => ht (h ▸ hl)]
    obtain ⟨y, hy, hyb⟩ := ih a b hb'
    by_cases hyt : 0 ≤ y ⬝ᵥ a t
    · refine ⟨y, fun l hl => ?_, hyb⟩
      rcases mem_insert.1 hl with rfl | hl
      · exact hyt
      · exact hy l hl
    · replace hyt := not_le.1 hyt
      obtain ⟨α, hα⟩ : ∃ α : ℝ, α = -(y ⬝ᵥ a t) := ⟨_, rfl⟩
      have hαpos : 0 < α := by linarith
      -- project the remaining generators and `b` onto the hyperplane `y = 0` along `a t`
      let a' : ι → κ → ℝ := fun l => α • a l + (y ⬝ᵥ a l) • a t
      let b' : κ → ℝ := α • b + (y ⬝ᵥ b) • a t
      have hb'' : ¬ InCone a' s b' := by
        rintro ⟨c, hc, hcb⟩
        apply hb
        set S' := ∑ l ∈ s, c l * (y ⬝ᵥ a l) with hS'
        refine ⟨fun l => if l = t then (S' - y ⬝ᵥ b) / α else c l, ?_, ?_⟩
        · intro l hl
          dsimp only
          split_ifs with h
          · apply div_nonneg _ hαpos.le
            have : 0 ≤ S' := sum_nonneg fun l hl => mul_nonneg (hc l hl) (hy l hl)
            linarith
          · exact hc l ((mem_insert.1 hl).resolve_left h)
        · rw [sum_insert ht]
          dsimp only
          rw [ite_eq_left rfl]
          have hs : ∑ l ∈ s, (if l = t then (S' - y ⬝ᵥ b) / α else c l) • a l =
              ∑ l ∈ s, c l • a l :=
            sum_congr rfl fun l hl => by rw [ite_eq_right fun (h : l = t) => ht (h ▸ hl)]
          rw [hs]
          funext k
          have hk := congrFun hcb k
          simp only [b', a', Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.sum_apply] at hk ⊢
          have e : ∑ l ∈ s, c l * (α * a l k + (y ⬝ᵥ a l) * a t k) =
              α * ∑ l ∈ s, c l * a l k + S' * a t k := by
            rw [hS', mul_sum, sum_mul, ← sum_add_distrib]
            exact sum_congr rfl fun l _ => by ring
          rw [e] at hk
          have hα0 : α ≠ 0 := hαpos.ne'
          field_simp
          linear_combination hk
      obtain ⟨y', hy', hy'b⟩ := ih a' b' hb''
      refine ⟨α • y' + (y' ⬝ᵥ a t) • y, fun l hl => ?_, ?_⟩
      · rcases mem_insert.1 hl with rfl | hl
        · have : (α • y' + (y' ⬝ᵥ a l) • y) ⬝ᵥ a l = 0 := by
            simp only [add_dotProduct, smul_dotProduct, smul_eq_mul]
            rw [hα]
            ring
          rw [this]
        · have e : (α • y' + (y' ⬝ᵥ a t) • y) ⬝ᵥ a l = y' ⬝ᵥ a' l := by
            simp only [a', add_dotProduct, smul_dotProduct, dotProduct_add, dotProduct_smul,
              smul_eq_mul]
            ring
          rw [e]
          exact hy' l hl
      · have e : (α • y' + (y' ⬝ᵥ a t) • y) ⬝ᵥ b = y' ⬝ᵥ b' := by
          simp only [b', add_dotProduct, smul_dotProduct, dotProduct_add, dotProduct_smul,
            smul_eq_mul]
          ring
        rw [e]
        exact hy'b

end Farkas

/-! ## Repairs and certificates -/

variable {n m : ℕ}

/-- A **first-order repair**: a nonnegative intervention direction `δ` that does not decrease any kept quantity
(`C j · δ ≥ 0`) and strictly increases the harm reduction (`g · δ > 0`). -/
def Improving (g : Fin n → ℝ) (C : Fin m → Fin n → ℝ) (δ : Fin n → ℝ) : Prop :=
  (∀ i, 0 ≤ δ i) ∧ (∀ j, 0 ≤ ∑ i, C j i * δ i) ∧ 0 < ∑ i, g i * δ i

/-- A **no-repair certificate**: nonnegative prices `μ` on the kept quantities with `g + Cᵀ μ ≤ 0`, i.e. for every
single intervention coordinate the harm it removes is at most the `μ`-priced loss it causes. -/
def Certificate (g : Fin n → ℝ) (C : Fin m → Fin n → ℝ) (μ : Fin m → ℝ) : Prop :=
  (∀ j, 0 ≤ μ j) ∧ ∀ i, g i + ∑ j, μ j * C j i ≤ 0

/-- **A certificate rules out every first-order repair** (the easy direction). For a repair `δ`,
`0 < g·δ ≤ g·δ + μ·(Cδ) = (g + Cᵀμ)·δ ≤ 0`. -/
theorem no_improving_of_certificate {g : Fin n → ℝ} {C : Fin m → Fin n → ℝ} {μ : Fin m → ℝ}
    {δ : Fin n → ℝ} (hμ : Certificate g C μ) : ¬ Improving g C δ := by
  rintro ⟨hδ, hC, hg⟩
  obtain ⟨hμ0, hμ⟩ := hμ
  have h1 : ∑ i, (g i + ∑ j, μ j * C j i) * δ i ≤ 0 :=
    sum_nonpos fun i _ => by nlinarith [hμ i, hδ i]
  have h2 : ∑ i, (g i + ∑ j, μ j * C j i) * δ i =
      ∑ i, g i * δ i + ∑ j, μ j * ∑ i, C j i * δ i := by
    simp only [add_mul, sum_add_distrib, sum_mul, mul_sum]
    rw [sum_comm (s := univ) (t := univ)]
    congr 1
    exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring
  have h3 : 0 ≤ ∑ j, μ j * ∑ i, C j i * δ i := sum_nonneg fun j _ => mul_nonneg (hμ0 j) (hC j)
  linarith

/-- **Theorem of alternatives for first-order repairs (Farkas–Gale).** With `δ ≥ 0` and the kept quantities
`C j · δ ≥ 0`, a strict first-order harm reduction `g · δ > 0` is possible **if and only if** there is no nonnegative
price vector `μ` with `g + Cᵀ μ ≤ 0`. Exactly one of "a repair direction" and "a certificate" exists, so a no-repair
claim can be checked by exhibiting `μ`, and a failed certificate search yields a repair direction. -/
theorem repair_alternative (g : Fin n → ℝ) (C : Fin m → Fin n → ℝ) :
    (∃ δ, Improving g C δ) ↔ ¬ ∃ μ, Certificate g C μ := by
  constructor
  · rintro ⟨δ, hδ⟩ ⟨μ, hμ⟩
    exact no_improving_of_certificate hμ hδ
  · intro hno
    -- generators: the kept-quantity gradients and the coordinate vectors (for `δ ≥ 0`)
    let a : Fin m ⊕ Fin n → Fin n → ℝ := Sum.elim (fun j => C j) (fun i => Pi.single i 1)
    have hcone : ¬ InCone a univ (-g) := by
      rintro ⟨c, hc, hcg⟩
      apply hno
      refine ⟨fun j => c (Sum.inl j), fun j => hc _ (mem_univ _), fun i => ?_⟩
      have hi := congrFun hcg i
      simp only [a, Fintype.sum_sum_type, Finset.sum_apply, Pi.neg_apply,
        Pi.smul_apply, Sum.elim_inl, Sum.elim_inr, smul_eq_mul, Pi.single_apply, mul_ite, mul_one,
        mul_zero, sum_ite_eq, mem_univ, ite_true] at hi
      have := hc (Sum.inr i) (mem_univ _)
      linarith
    obtain ⟨y, hy, hyg⟩ := farkas univ a (-g) hcone
    refine ⟨y, fun i => ?_, fun j => ?_, ?_⟩
    · have := hy (Sum.inr i) (mem_univ _)
      simpa [a] using this
    · have := hy (Sum.inl j) (mem_univ _)
      simpa [a, dotProduct, mul_comm] using this
    · rw [dotProduct_neg, neg_lt_zero, dotProduct_comm] at hyg
      exact hyg

/-- **One kept quantity.** With a single quantity `c` that must not decrease, a first-order repair exists if and only
if there is no `μ ≥ 0` with `g ≤ -μ c` coordinatewise. -/
theorem repair_alternative_single (g c : Fin n → ℝ) :
    (∃ δ : Fin n → ℝ, (∀ i, 0 ≤ δ i) ∧ 0 ≤ ∑ i, c i * δ i ∧ 0 < ∑ i, g i * δ i) ↔
      ¬ ∃ μ : ℝ, 0 ≤ μ ∧ ∀ i, g i ≤ -(μ * c i) := by
  have h := repair_alternative g (fun _ : Fin 1 => c)
  simp only [Improving, Certificate, Fin.forall_fin_one, Fin.sum_univ_one] at h
  rw [h]
  constructor
  · rintro hno ⟨μ, hμ, hμc⟩
    exact hno ⟨fun _ => μ, hμ, fun i => by linarith [hμc i]⟩
  · rintro hno ⟨μ, hμ, hμc⟩
    exact hno ⟨μ 0, hμ, fun i => by linarith [hμc i]⟩

/-- **Two-sided interventions.** If the intervention strengths may also be negative (steering in either direction),
a first-order repair exists if and only if there is no `μ ≥ 0` with `g + Cᵀ μ = 0`, i.e. iff the harm gradient is not
a nonnegative combination of the negated kept-quantity gradients. -/
theorem repair_alternative_free (g : Fin n → ℝ) (C : Fin m → Fin n → ℝ) :
    (∃ δ : Fin n → ℝ, (∀ j, 0 ≤ ∑ i, C j i * δ i) ∧ 0 < ∑ i, g i * δ i) ↔
      ¬ ∃ μ : Fin m → ℝ, (∀ j, 0 ≤ μ j) ∧ ∀ i, g i + ∑ j, μ j * C j i = 0 := by
  constructor
  · rintro ⟨δ, hC, hg⟩ ⟨μ, hμ0, hμ⟩
    have h2 : ∑ i, (g i + ∑ j, μ j * C j i) * δ i =
        ∑ i, g i * δ i + ∑ j, μ j * ∑ i, C j i * δ i := by
      simp only [add_mul, sum_add_distrib, sum_mul, mul_sum]
      rw [sum_comm (s := univ) (t := univ)]
      congr 1
      exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring
    have h1 : ∑ i, (g i + ∑ j, μ j * C j i) * δ i = 0 := by simp [hμ]
    have h3 : 0 ≤ ∑ j, μ j * ∑ i, C j i * δ i := sum_nonneg fun j _ => mul_nonneg (hμ0 j) (hC j)
    linarith
  · intro hno
    have hcone : ¬ InCone (fun j => C j) univ (-g) := by
      rintro ⟨c, hc, hcg⟩
      apply hno
      refine ⟨c, fun j => hc j (mem_univ _), fun i => ?_⟩
      have hi := congrFun hcg i
      simp only [Finset.sum_apply, Pi.neg_apply, Pi.smul_apply, smul_eq_mul] at hi
      linarith
    obtain ⟨y, hy, hyg⟩ := farkas univ (fun j => C j) (-g) hcone
    refine ⟨y, fun j => ?_, ?_⟩
    · have := hy j (mem_univ _)
      simpa [dotProduct, mul_comm] using this
    · rw [dotProduct_neg, neg_lt_zero, dotProduct_comm] at hyg
      exact hyg

end Repair

end
