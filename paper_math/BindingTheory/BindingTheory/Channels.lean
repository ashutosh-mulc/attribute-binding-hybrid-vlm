import Mathlib

/-!
# Channels: exact decomposition of an effect over a set of switches

An effect `v T` (for instance the mean pairing score `H` of a model) is measured with exactly the channels in the open
set `T` switched on. The Harsanyi dividend `dividend v T` is the part of the effect that needs all of `T` together; the
dividends add up to the effect (Möbius inversion), and the Shapley share of a channel is the sum of the dividends it
takes part in, each split equally among its members. These identities are what the channel factorial (experiment T1b)
reports.
-/

open Finset

noncomputable section

namespace Channels

variable {ι : Type*} [DecidableEq ι] [Fintype ι]

/-- Harsanyi dividend (Möbius transform) of the open set `T`. -/
def dividend (v : Finset ι → ℝ) (T : Finset ι) : ℝ :=
  ∑ S ∈ T.powerset, (-1 : ℝ) ^ (T.card - S.card) * v S

/-- Shapley share of channel `i`: every dividend it takes part in, split equally among the members. -/
def shapley (v : Finset ι → ℝ) (i : ι) : ℝ :=
  ∑ T ∈ (univ : Finset ι).powerset.filter (fun T => i ∈ T), dividend v T / T.card

theorem dividend_empty (v : Finset ι → ℝ) : dividend v ∅ = v ∅ := by
  simp [dividend]

omit [Fintype ι] in
/-- Recurrence for the dividend when a new channel `a` is added to `T`. -/
theorem dividend_insert (v : Finset ι → ℝ) {a : ι} {T : Finset ι} (ha : a ∉ T) :
    dividend v (insert a T) = dividend (fun S => v (insert a S)) T - dividend v T := by
  unfold dividend
  rw [sum_powerset_insert ha, card_insert_of_notMem ha]
  have h1 : ∀ S ∈ T.powerset,
      (-1 : ℝ) ^ (T.card + 1 - S.card) * v S = -((-1 : ℝ) ^ (T.card - S.card) * v S) := by
    intro S hS
    have : S.card ≤ T.card := card_le_card (mem_powerset.1 hS)
    rw [show T.card + 1 - S.card = (T.card - S.card) + 1 by omega, pow_succ]
    ring
  have h2 : ∀ S ∈ T.powerset,
      (-1 : ℝ) ^ (T.card + 1 - (insert a S).card) * v (insert a S) =
        (-1 : ℝ) ^ (T.card - S.card) * v (insert a S) := by
    intro S hS
    have haS : a ∉ S := fun h => ha (mem_powerset.1 hS h)
    rw [card_insert_of_notMem haS]
    congr 2
    omega
  rw [sum_congr rfl h1, sum_congr rfl h2, sum_neg_distrib]
  ring

theorem dividend_singleton (v : Finset ι → ℝ) (i : ι) : dividend v {i} = v {i} - v ∅ := by
  have h := dividend_insert v (notMem_empty i)
  simpa [dividend_empty] using h

theorem dividend_pair (v : Finset ι → ℝ) (i j : ι) (hij : i ≠ j) :
    dividend v {i, j} = v {i, j} - v {i} - v {j} + v ∅ := by
  have hi : i ∉ ({j} : Finset ι) := by simpa using hij
  rw [dividend_insert v hi, dividend_singleton, dividend_singleton, insert_empty]
  ring

/-- **Möbius inversion.** The dividends of the subsets of `T` add up to the effect of `T`. -/
theorem sum_dividend (v : Finset ι → ℝ) (T : Finset ι) : ∑ S ∈ T.powerset, dividend v S = v T := by
  induction T using Finset.induction_on generalizing v with
  | empty => simp [dividend_empty]
  | insert a T ha ih =>
    rw [sum_powerset_insert ha]
    have h : ∀ S ∈ T.powerset,
        dividend v (insert a S) = dividend (fun S => v (insert a S)) S - dividend v S := by
      intro S hS
      exact dividend_insert v fun h => ha (mem_powerset.1 hS h)
    rw [sum_congr rfl h, sum_sub_distrib, ih (fun S => v (insert a S))]
    ring

/-- The dividends are the only decomposition: if some `m` adds up to `v` on every set, it is the dividend. -/
theorem dividend_unique (v m : Finset ι → ℝ) (hm : ∀ T, ∑ S ∈ T.powerset, m S = v T) (T : Finset ι) :
    m T = dividend v T := by
  have hd : ∀ T : Finset ι, ∑ S ∈ T.powerset, (m S - dividend v S) = 0 := by
    intro T
    rw [sum_sub_distrib, hm, sum_dividend, sub_self]
  suffices H : m T - dividend v T = 0 by linarith
  induction T using Finset.strongInduction with
  | H T ih =>
    have h0 : ∑ S ∈ T.powerset.erase T, (m S - dividend v S) = 0 := by
      refine sum_eq_zero fun S hS => ih S ?_
      obtain ⟨hne, hsub⟩ := mem_erase.1 hS
      exact ssubset_of_subset_of_ne (mem_powerset.1 hsub) hne
    have := add_sum_erase T.powerset (fun S => m S - dividend v S) (mem_powerset_self T)
    rw [h0, hd T, add_zero] at this
    exact this

/-- **Shapley efficiency.** The shares of the channels add up to the effect of opening all of them. -/
theorem shapley_efficiency (v : Finset ι → ℝ) : ∑ i, shapley v i = v univ - v ∅ := by
  have key : ∀ T : Finset ι, ∑ i, (if i ∈ T then dividend v T / T.card else 0) =
      dividend v T - if T = ∅ then dividend v T else 0 := by
    intro T
    rw [sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul]
    by_cases hT : T = ∅
    · subst hT
      simp
    · have hc : (T.card : ℝ) ≠ 0 := by
        simpa [card_eq_zero] using hT
      simp only [hT, ↓reduceIte, sub_zero]
      field_simp
  unfold shapley
  calc ∑ i, ∑ T ∈ (univ : Finset ι).powerset.filter (fun T => i ∈ T), dividend v T / T.card
      = ∑ i, ∑ T ∈ (univ : Finset ι).powerset, (if i ∈ T then dividend v T / T.card else 0) := by
        simp only [sum_filter]
    _ = ∑ T ∈ (univ : Finset ι).powerset, ∑ i, (if i ∈ T then dividend v T / T.card else 0) :=
        sum_comm
    _ = ∑ T ∈ (univ : Finset ι).powerset, (dividend v T - if T = ∅ then dividend v T else 0) :=
        sum_congr rfl fun T _ => key T
    _ = v univ - v ∅ := by
        rw [sum_sub_distrib, sum_dividend, sum_ite_eq']
        simp [dividend_empty]

/-- The dividends that involve channel `i` add up to its leave-one-out drop. -/
theorem sum_dividend_mem (v : Finset ι → ℝ) (i : ι) :
    ∑ T ∈ (univ : Finset ι).powerset.filter (fun T => i ∈ T), dividend v T = v univ - v (univ.erase i) := by
  have hsplit := sum_filter_add_sum_filter_not (univ : Finset ι).powerset (fun T => i ∈ T)
    (dividend v)
  have hnot : (univ : Finset ι).powerset.filter (fun T => ¬ i ∈ T) = (univ.erase i).powerset := by
    ext T
    simp only [mem_filter, mem_powerset, subset_univ, true_and]
    constructor
    · intro hi x hx
      exact mem_erase.2 ⟨fun h => hi (h ▸ hx), mem_univ x⟩
    · intro hT hi
      exact (notMem_erase i univ) (hT hi)
  rw [hnot, sum_dividend, sum_dividend] at hsplit
  linarith

/-- **What single channels do not carry, interactions do.** The dividends of the sets with at least two channels add
up to the total effect minus the single-channel effects. -/
theorem sum_dividend_two_le (v : Finset ι → ℝ) :
    ∑ T ∈ (univ : Finset ι).powerset.filter (fun T => 2 ≤ T.card), dividend v T =
      (v univ - v ∅) - ∑ i, (v {i} - v ∅) := by
  have hsplit := sum_filter_add_sum_filter_not (univ : Finset ι).powerset (fun T => 2 ≤ T.card)
    (dividend v)
  have h0 : (∅ : Finset ι) ∉ (univ : Finset ι).map ⟨singleton, singleton_injective⟩ := by
    simp [eq_comm]
  have hsmall : (univ : Finset ι).powerset.filter (fun T => ¬ 2 ≤ T.card) =
      cons ∅ ((univ : Finset ι).map ⟨singleton, singleton_injective⟩) h0 := by
    ext T
    simp only [mem_filter, mem_powerset, subset_univ, true_and, mem_cons, mem_map, mem_univ,
      Function.Embedding.coeFn_mk]
    constructor
    · intro hT
      rcases Nat.lt_or_ge T.card 1 with h | h
      · left
        exact card_eq_zero.1 (by omega)
      · right
        obtain ⟨a, ha⟩ := card_eq_one.1 (show T.card = 1 by omega)
        exact ⟨a, ha.symm⟩
    · rintro (h | ⟨a, rfl⟩)
      · subst h
        simp
      · simp
  rw [hsmall, sum_cons, sum_map, sum_dividend] at hsplit
  simp only [Function.Embedding.coeFn_mk, dividend_empty, dividend_singleton] at hsplit
  linarith

/-- A pure conjunction: the effect `h` appears exactly when both `i` and `j` are open. Its only nonzero dividend is the
pair, and the two channels share it equally. -/
theorem conjunction_dividend (h : ℝ) (i j : ι) (hij : i ≠ j) (T : Finset ι) :
    dividend (fun S => if i ∈ S ∧ j ∈ S then h else 0) T = if T = {i, j} then h else 0 := by
  refine (dividend_unique _ (fun S => if S = {i, j} then h else 0) ?_ T).symm
  intro U
  rw [sum_ite_eq']
  simp only [mem_powerset, insert_subset_iff, singleton_subset_iff]

theorem conjunction_shapley (h : ℝ) (i j : ι) (hij : i ≠ j) (k : ι) :
    shapley (fun S => if i ∈ S ∧ j ∈ S then h else 0) k = if k = i ∨ k = j then h / 2 else 0 := by
  unfold shapley
  rw [sum_congr rfl fun T _ => by rw [conjunction_dividend h i j hij T]]
  simp only [ite_div, zero_div]
  rw [sum_ite_eq']
  simp only [mem_filter, mem_powerset, subset_univ, true_and, mem_insert, mem_singleton,
    card_pair hij]
  norm_num

end Channels

end
