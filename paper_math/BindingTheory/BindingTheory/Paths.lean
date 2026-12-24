import BindingTheory.Channels

/-!
# Dividends of a path-additive effect

Suppose the measured effect is a sum of contributions of routes ("paths") through the network, and a path delivers its
contribution `w π` exactly when every channel it uses is open: path `π` uses the channel set `C π`, and with the open
set `S` the effect is

  `v S = ∑ π, if C π ⊆ S then w π else 0`.

Then the Harsanyi dividend of a set `T` is *exactly* the total weight of the paths whose channel set is `T`
(`dividend_of_paths`). Consequences:

* A path that needs two channels shows up as an interaction of those two channels, and nowhere else
  (`conjunction_of_path`); with nonnegative path weights it bounds the interaction from below whatever the other paths
  do (`dividend_ge_of_path`). So a structural path *forces* an interaction.
* Every effect is a signed path sum (`path_representation`), and an effect is a sum of **nonnegative** paths if and only
  if all its dividends are nonnegative (`nonneg_path_game_iff`; these are the totally monotone games). With signed
  paths, contributions with the same channel set can cancel, so a zero dividend does not rule out a path; with
  nonnegative paths it does (`dividend_eq_zero_iff_of_nonneg`).
* The Shapley share of a channel splits each path equally among the channels it uses (`shapley_of_paths`).
* **Ablation versus isolation.** Closing channel `i` (leave-one-out) removes every path through `i`
  (`ablation_of_paths`); opening `i` alone recovers only the paths that use `i` and nothing else
  (`isolation_of_paths`). The gap is exactly the weight of the multi-channel paths through `i`
  (`ablation_sub_isolation`): a channel can be indispensable in the full wiring and weak in isolation.
-/

open Finset

noncomputable section

namespace Channels

universe u

variable {ι : Type u} [DecidableEq ι] [Fintype ι]

/-- **Dividends of a path-additive effect.** If the effect is a sum of path contributions and a path is active exactly
when all its channels are open, the dividend of `T` collects exactly the paths whose channel set is `T`. -/
theorem dividend_of_paths {P : Type*} [Fintype P] (C : P → Finset ι) (w : P → ℝ) (T : Finset ι) :
    dividend (fun S => ∑ π, if C π ⊆ S then w π else 0) T = ∑ π, if C π = T then w π else 0 := by
  refine (dividend_unique _ (fun T => ∑ π, if C π = T then w π else 0) ?_ T).symm
  intro U
  rw [sum_comm]
  refine sum_congr rfl fun π _ => ?_
  rw [sum_ite_eq]
  simp only [mem_powerset]

/-- **No path, no interaction.** If no path uses exactly the channel set `T`, its dividend is zero. -/
theorem dividend_eq_zero_of_no_path {P : Type*} [Fintype P] (C : P → Finset ι) (w : P → ℝ) (T : Finset ι)
    (hT : ∀ π, C π ≠ T) : dividend (fun S => ∑ π, if C π ⊆ S then w π else 0) T = 0 := by
  rw [dividend_of_paths]
  exact sum_eq_zero fun π _ => by rw [ite_eq_right (hT π)]

/-- **A single two-channel path is a pure interaction.** A path through the two channels `i ≠ j` with weight `w`
gives dividend `w` on `{i, j}` and `0` on every other set, and its Shapley value is split `w / 2`, `w / 2` between
`i` and `j`. -/
theorem conjunction_of_path (i j : ι) (hij : i ≠ j) (w : ℝ) :
    (∀ T, dividend (fun S => if ({i, j} : Finset ι) ⊆ S then w else 0) T = if T = {i, j} then w else 0) ∧
      ∀ k, shapley (fun S => if ({i, j} : Finset ι) ⊆ S then w else 0) k =
        if k = i ∨ k = j then w / 2 else 0 := by
  have hv : (fun S : Finset ι => if ({i, j} : Finset ι) ⊆ S then w else 0) =
      fun S => if i ∈ S ∧ j ∈ S then w else 0 := by
    funext S
    simp only [insert_subset_iff, singleton_subset_iff]
  refine ⟨fun T => ?_, fun k => ?_⟩
  · have h := dividend_of_paths (fun _ : Unit => ({i, j} : Finset ι)) (fun _ => w) T
    simpa only [Fintype.sum_unique, eq_comm (b := T)] using h
  · rw [hv]
    exact conjunction_shapley w i j hij k

/-- **A structural path forces an interaction.** If all path weights are nonnegative, the dividend of `T` is at least
the weight of any single path whose channel set is `T`, whatever the other paths are. -/
theorem dividend_ge_of_path {P : Type*} [Fintype P] (C : P → Finset ι) (w : P → ℝ) (hw : ∀ π, 0 ≤ w π)
    (π₀ : P) : w π₀ ≤ dividend (fun S => ∑ π, if C π ⊆ S then w π else 0) (C π₀) := by
  rw [dividend_of_paths]
  have h := single_le_sum (f := fun π => if C π = C π₀ then w π else 0)
    (fun π _ => by split_ifs <;> simp [hw π]) (mem_univ π₀)
  simpa using h

/-- With nonnegative path weights every dividend is nonnegative. -/
theorem dividend_nonneg_of_paths {P : Type*} [Fintype P] (C : P → Finset ι) (w : P → ℝ)
    (hw : ∀ π, 0 ≤ w π) (T : Finset ι) : 0 ≤ dividend (fun S => ∑ π, if C π ⊆ S then w π else 0) T := by
  rw [dividend_of_paths]
  exact sum_nonneg fun π _ => by split_ifs <;> simp [hw π]

/-- **Zero interaction means no path (nonnegative weights).** With nonnegative path weights, the dividend of `T`
vanishes exactly when every path with channel set `T` has weight zero. (With signed weights this fails: two paths with
the same channel set and opposite weights cancel.) -/
theorem dividend_eq_zero_iff_of_nonneg {P : Type*} [Fintype P] (C : P → Finset ι) (w : P → ℝ)
    (hw : ∀ π, 0 ≤ w π) (T : Finset ι) :
    dividend (fun S => ∑ π, if C π ⊆ S then w π else 0) T = 0 ↔ ∀ π, C π = T → w π = 0 := by
  rw [dividend_of_paths, sum_eq_zero_iff_of_nonneg fun π _ => by split_ifs <;> simp [hw π]]
  constructor
  · intro h π hπ
    simpa [hπ] using h π (mem_univ π)
  · intro h π _
    split_ifs with hπ
    · exact h π hπ
    · rfl

/-- **Every effect is a signed path sum.** Taking one path per channel set, weighted by its dividend, reproduces the
effect (Möbius inversion). So path-additivity alone is no restriction: the content of a path model is in *which*
channel sets carry paths and with which signs. -/
theorem path_representation (v : Finset ι → ℝ) (S : Finset ι) :
    v S = ∑ T : Finset ι, if T ⊆ S then dividend v T else 0 := by
  rw [← sum_filter, ← sum_dividend v S]
  congr 1
  ext T
  simp

/-- **Nonnegative path models are the totally monotone effects.** An effect is a sum of nonnegative contributions of
AND-paths (each active iff all its channels are open) if and only if all its dividends are nonnegative. -/
theorem nonneg_path_game_iff (v : Finset ι → ℝ) :
    (∃ (P : Type u) (_ : Fintype P) (C : P → Finset ι) (w : P → ℝ),
        (∀ π, 0 ≤ w π) ∧ ∀ S, v S = ∑ π, if C π ⊆ S then w π else 0) ↔
      ∀ T, 0 ≤ dividend v T := by
  constructor
  · rintro ⟨P, _, C, w, hw, hv⟩ T
    have : v = fun S => ∑ π, if C π ⊆ S then w π else 0 := funext hv
    rw [this]
    exact dividend_nonneg_of_paths C w hw T
  · intro h
    exact ⟨Finset ι, inferInstance, id, dividend v, h, path_representation v⟩

/-- **Shapley shares of a path-additive effect.** Each path's weight is split equally among the channels it uses. -/
theorem shapley_of_paths {P : Type*} [Fintype P] (C : P → Finset ι) (w : P → ℝ) (i : ι) :
    shapley (fun S => ∑ π, if C π ⊆ S then w π else 0) i =
      ∑ π, if i ∈ C π then w π / (C π).card else 0 := by
  unfold shapley
  simp only [dividend_of_paths, sum_div]
  rw [sum_comm]
  refine sum_congr rfl fun π _ => ?_
  have h : ∀ T ∈ (univ : Finset ι).powerset.filter (fun T => i ∈ T),
      (if C π = T then w π else 0) / (T.card : ℝ) = if C π = T then w π / (C π).card else 0 := by
    intro T _
    split_ifs with hT
    · rw [hT]
    · exact zero_div _
  rw [sum_congr rfl h, sum_ite_eq]
  simp

/-- **Ablation.** Closing channel `i` with all others open removes exactly the paths that use `i`. -/
theorem ablation_of_paths {P : Type*} [Fintype P] (C : P → Finset ι) (w : P → ℝ) (i : ι) :
    (∑ π, if C π ⊆ univ then w π else 0) - (∑ π, if C π ⊆ univ.erase i then w π else 0) =
      ∑ π, if i ∈ C π then w π else 0 := by
  rw [← sum_sub_distrib]
  refine sum_congr rfl fun π _ => ?_
  have hsub : C π ⊆ univ.erase i ↔ i ∉ C π := by
    constructor
    · intro h hi
      exact notMem_erase i univ (h hi)
    · intro h x hx
      exact mem_erase.2 ⟨fun e => h (e ▸ hx), mem_univ x⟩
  rw [ite_eq_left (subset_univ _)]
  by_cases hi : i ∈ C π
  · rw [ite_eq_right (fun h => hsub.1 h hi), ite_eq_left hi, sub_zero]
  · rw [ite_eq_left (hsub.2 hi), ite_eq_right hi, sub_self]

/-- **Isolation.** Opening channel `i` alone (all others closed) recovers exactly the paths that use `i` and no other
channel. -/
theorem isolation_of_paths {P : Type*} [Fintype P] (C : P → Finset ι) (w : P → ℝ) (i : ι) :
    (∑ π, if C π ⊆ {i} then w π else 0) - (∑ π, if C π ⊆ ∅ then w π else 0) =
      ∑ π, if C π = {i} then w π else 0 := by
  rw [← dividend_of_paths C w {i}, dividend_singleton]

/-- **Ablation exceeds isolation by the multi-channel paths.** The leave-one-out drop of channel `i` minus its
isolated effect is exactly the weight of the paths through `i` that also need another channel. A channel whose paths
all need a partner is indispensable under ablation yet silent in isolation; with nonnegative weights the gap is
nonnegative. -/
theorem ablation_sub_isolation {P : Type*} [Fintype P] (C : P → Finset ι) (w : P → ℝ) (i : ι) :
    ((∑ π, if C π ⊆ univ then w π else 0) - (∑ π, if C π ⊆ univ.erase i then w π else 0)) -
        ((∑ π, if C π ⊆ {i} then w π else 0) - (∑ π, if C π ⊆ ∅ then w π else 0)) =
      ∑ π, if i ∈ C π ∧ C π ≠ {i} then w π else 0 := by
  rw [ablation_of_paths, isolation_of_paths, ← sum_sub_distrib]
  refine sum_congr rfl fun π _ => ?_
  by_cases h1 : C π = {i}
  · simp [h1]
  · by_cases h2 : i ∈ C π
    · simp [h1, h2]
    · simp [h1, h2]

end Channels

end
