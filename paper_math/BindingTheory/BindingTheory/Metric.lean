import BindingTheory.Channels

/-!
# Which channel conclusions survive a change of metric

The channel factorial measures an effect `v T` for every open set `T` of channels and splits it into Harsanyi
dividends (`Channels.dividend`). The effect can be read on several scales: the mean logit contrast, the strict
accuracy, a probability. A change of scale is a map `f : ℝ → ℝ` applied to every cell, `T ↦ f (v T)`.

This file says exactly which conclusions survive such a change.

* **Linear rescaling** multiplies every dividend and every Shapley share by the same constant
  (`dividend_smul`, `shapley_smul`), and an affine recoding does the same for every nonempty set (`dividend_affine`).
  Ratios of shares, and the sign pattern of the dividends, are therefore scale-free under linear changes.
* **Nothing else keeps interactions.** A monotone recoding that keeps "no interaction" for every additive two-channel
  effect is linear (`metric_preserves_interactions_iff`), or affine if we do not pin `f 0 = 0`
  (`metric_preserves_interactions_iff_affine`). The proof goes through Cauchy's functional equation: an additive
  monotone map of the reals is linear (`monotone_additive_linear`).
* **Interactions are not ordinal.** For any effect that rises strictly as channels open, the pairwise interaction can
  be made equal to *any* real number by a continuous strictly increasing recoding of the scale
  (`interaction_not_ordinal`). Its sign, in particular, is not a property of the ranking of the cells.
* **What is ordinal** is the ranking of the cells themselves (`cell_order_invariant`, `cell_eq_invariant`).

So the dividend shares reported for the logit contrast are statements about that scale; on another scale (accuracy,
probability) only the ranking of the cells is guaranteed to carry over.
-/

open Finset

noncomputable section

namespace Channels

/-! ## Linear and affine changes of scale -/

section General

variable {ι : Type*} [DecidableEq ι] [Fintype ι]

omit [DecidableEq ι] [Fintype ι] in
/-- **Linear invariance.** Rescaling the metric by `c` rescales every dividend by `c`. -/
theorem dividend_smul (c : ℝ) (v : Finset ι → ℝ) (T : Finset ι) :
    dividend (fun S => c * v S) T = c * dividend v T := by
  unfold dividend
  rw [mul_sum]
  refine sum_congr rfl fun S _ => ?_
  ring

omit [Fintype ι] in
/-- A constant effect has no dividend on any nonempty set. -/
theorem dividend_const (d : ℝ) {T : Finset ι} (hT : T.Nonempty) : dividend (fun _ => d) T = 0 := by
  obtain ⟨a, ha⟩ := hT
  have h := dividend_insert (fun _ : Finset ι => d) (notMem_erase a T)
  rw [insert_erase ha] at h
  rw [h, sub_self]

omit [DecidableEq ι] [Fintype ι] in
/-- Dividends are additive in the effect. -/
theorem dividend_add (v w : Finset ι → ℝ) (T : Finset ι) :
    dividend (fun S => v S + w S) T = dividend v T + dividend w T := by
  unfold dividend
  rw [← sum_add_distrib]
  refine sum_congr rfl fun S _ => ?_
  ring

omit [Fintype ι] in
/-- **Affine invariance.** An affine recoding `x ↦ c x + d` of the metric multiplies every dividend of a nonempty set
by `c` (the offset `d` only moves the empty cell). -/
theorem dividend_affine (c d : ℝ) (v : Finset ι → ℝ) {T : Finset ι} (hT : T.Nonempty) :
    dividend (fun S => c * v S + d) T = c * dividend v T := by
  have h := dividend_add (fun S => c * v S) (fun _ => d) T
  rw [h, dividend_smul, dividend_const d hT, add_zero]

/-- **Linear invariance of the Shapley shares.** Rescaling the metric by `c` rescales every Shapley share by `c`, so
the *relative* shares of the channels do not depend on a linear choice of units. -/
theorem shapley_smul (c : ℝ) (v : Finset ι → ℝ) (i : ι) :
    shapley (fun S => c * v S) i = c * shapley v i := by
  unfold shapley
  rw [mul_sum]
  refine sum_congr rfl fun T _ => ?_
  rw [dividend_smul, mul_div_assoc]

omit [DecidableEq ι] [Fintype ι] in
/-- **Ordinal invariance of the cells (order).** A strictly increasing recoding of the metric keeps the comparison of
any two cells of the factorial. -/
theorem cell_order_invariant (f : ℝ → ℝ) (hf : StrictMono f) (v : Finset ι → ℝ) (S T : Finset ι) :
    v S ≤ v T ↔ f (v S) ≤ f (v T) :=
  hf.le_iff_le.symm

omit [DecidableEq ι] [Fintype ι] in
/-- **Ordinal invariance of the cells (ties).** A strictly increasing recoding of the metric keeps which cells are
tied. -/
theorem cell_eq_invariant (f : ℝ → ℝ) (hf : StrictMono f) (v : Finset ι → ℝ) (S T : Finset ι) :
    v S = v T ↔ f (v S) = f (v T) :=
  hf.injective.eq_iff.symm

omit [DecidableEq ι] [Fintype ι] in
/-- Strict comparisons of cells are ordinal too. -/
theorem cell_lt_invariant (f : ℝ → ℝ) (hf : StrictMono f) (v : Finset ι → ℝ) (S T : Finset ι) :
    v S < v T ↔ f (v S) < f (v T) :=
  hf.lt_iff_lt.symm

end General

/-! ## Two channels: the additive game and Cauchy's equation -/

/-- The additive two-channel effect: channel `0` adds `a`, channel `1` adds `b`, with no interaction. -/
def add2 (a b : ℝ) : Finset (Fin 2) → ℝ :=
  fun T => (if (0 : Fin 2) ∈ T then a else 0) + (if (1 : Fin 2) ∈ T then b else 0)

theorem univ_fin_two : (univ : Finset (Fin 2)) = {0, 1} := by
  decide

/-- The interaction of two channels, written out on the four cells. -/
theorem dividend_univ_fin_two (v : Finset (Fin 2) → ℝ) :
    dividend v univ = v univ - v {0} - v {1} + v ∅ := by
  rw [univ_fin_two, dividend_pair v 0 1 (by decide)]

/-- The additive two-channel effect has no interaction. -/
theorem dividend_add2 (a b : ℝ) : dividend (add2 a b) univ = 0 := by
  rw [dividend_univ_fin_two]
  simp [add2]

/-- Read on the scale `f`, the additive effect has interaction `f (a + b) - f a - f b + f 0`. -/
theorem dividend_comp_add2 (f : ℝ → ℝ) (a b : ℝ) :
    dividend (f ∘ add2 a b) univ = f (a + b) - f a - f b + f 0 := by
  rw [dividend_univ_fin_two]
  simp [add2]

/-- **No interaction on every additive effect ⇔ additive scale.** A recoding `f` with `f 0 = 0` reports zero interaction
for every additive two-channel effect exactly when it is additive, `f (a + b) = f a + f b`. -/
theorem interaction_free_iff_additive (f : ℝ → ℝ) :
    (f 0 = 0 ∧ ∀ a b, dividend (f ∘ add2 a b) univ = 0) ↔ ∀ a b, f (a + b) = f a + f b := by
  constructor
  · rintro ⟨h0, h⟩ a b
    have := h a b
    rw [dividend_comp_add2, h0] at this
    linarith
  · intro h
    have h0 : f 0 = 0 := by
      have := h 0 0
      rw [add_zero] at this
      linarith
    refine ⟨h0, fun a b => ?_⟩
    rw [dividend_comp_add2, h a b, h0]
    ring

/-- **Cauchy's functional equation under monotonicity.** An additive monotone map of the reals is linear:
`f x = f 1 * x`. (Additivity gives `f q = f 1 * q` on the rationals; monotonicity squeezes every real between
rationals.) -/
theorem monotone_additive_linear (f : ℝ → ℝ) (hm : Monotone f) (ha : ∀ a b, f (a + b) = f a + f b) :
    ∀ x, f x = f 1 * x := by
  let F : ℝ →+ ℝ := AddMonoidHom.mk' f ha
  have hq : ∀ q : ℚ, f q = f 1 * q := by
    intro q
    have h := map_ratCast_smul F ℝ ℝ q 1
    simpa [F, smul_eq_mul, mul_comm] using h
  have h0 : f 0 = 0 := by
    have := ha 0 0
    rw [add_zero] at this
    linarith
  have hc : 0 ≤ f 1 := by
    have := hm (zero_le_one : (0 : ℝ) ≤ 1)
    rwa [h0] at this
  intro x
  rcases lt_trichotomy (f x) (f 1 * x) with h | h | h
  · exfalso
    rcases hc.lt_or_eq with hc | hc
    · -- some rational `q < x` would have `f q > f x`
      obtain ⟨q, hq1, hq2⟩ := exists_rat_btwn (show f x / f 1 < x by rwa [div_lt_iff₀ hc, mul_comm])
      have h1 := hm hq2.le
      rw [hq] at h1
      rw [div_lt_iff₀ hc] at hq1
      linarith
    · obtain ⟨q, hq1⟩ := exists_rat_lt x
      have h1 := hm hq1.le
      rw [hq, ← hc] at h1
      rw [← hc] at h
      linarith
  · exact h
  · exfalso
    rcases hc.lt_or_eq with hc | hc
    · obtain ⟨q, hq1, hq2⟩ := exists_rat_btwn (show x < f x / f 1 by rwa [lt_div_iff₀ hc, mul_comm])
      have h1 := hm hq1.le
      rw [hq] at h1
      rw [lt_div_iff₀ hc] at hq2
      linarith
    · obtain ⟨q, hq1⟩ := exists_rat_gt x
      have h1 := hm hq1.le
      rw [hq, ← hc] at h1
      rw [← hc] at h
      linarith

/-- **A monotone change of metric keeps interactions iff it is linear.** For a monotone recoding `f` of the scale,
"every additive two-channel effect still shows zero interaction (and the closed cell stays at zero)" holds exactly when
`f` is multiplication by a constant. So a dividend share is a property of the chosen scale: reading the same factorial
on a nonlinear monotone scale (for instance accuracy or probability instead of the logit contrast) can create
interactions out of an additive effect. -/
theorem metric_preserves_interactions_iff (f : ℝ → ℝ) (hm : Monotone f) :
    (f 0 = 0 ∧ ∀ a b, dividend (f ∘ add2 a b) univ = 0) ↔ ∃ c, ∀ x, f x = c * x := by
  rw [interaction_free_iff_additive]
  constructor
  · intro ha
    exact ⟨f 1, monotone_additive_linear f hm ha⟩
  · rintro ⟨c, hc⟩ a b
    rw [hc, hc, hc]
    ring

/-- **Affine version.** Without pinning the closed cell, a monotone recoding keeps zero interaction on every additive
two-channel effect exactly when it is affine, `f x = c x + d`. -/
theorem metric_preserves_interactions_iff_affine (f : ℝ → ℝ) (hm : Monotone f) :
    (∀ a b, dividend (f ∘ add2 a b) univ = 0) ↔ ∃ c d, ∀ x, f x = c * x + d := by
  constructor
  · intro h
    have hg : (fun x => f x - f 0) 0 = 0 ∧
        ∀ a b, dividend ((fun x => f x - f 0) ∘ add2 a b) univ = 0 := by
      refine ⟨sub_self _, fun a b => ?_⟩
      have := h a b
      rw [dividend_comp_add2] at this ⊢
      linarith
    obtain ⟨c, hc⟩ := (metric_preserves_interactions_iff (fun x => f x - f 0)
      (fun x y hxy => by simpa using hm hxy)).1 hg
    exact ⟨c, f 0, fun x => by linarith [hc x]⟩
  · rintro ⟨c, d, hcd⟩ a b
    rw [dividend_comp_add2, hcd, hcd, hcd, hcd]
    ring

/-! ## The sign of an interaction is not ordinal -/

/-- The piecewise-linear recodings used below: identity, plus a ramp of slope `K` above `hi` and a ramp of slope `L`
below `lo`. -/
def ramp (lo hi K L : ℝ) (x : ℝ) : ℝ :=
  x + K * (max x hi - hi) + L * (min x lo - lo)

theorem ramp_strictMono (lo hi : ℝ) {K L : ℝ} (hK : 0 ≤ K) (hL : 0 ≤ L) : StrictMono (ramp lo hi K L) := by
  intro x y hxy
  unfold ramp
  have h1 : K * (max x hi - hi) ≤ K * (max y hi - hi) :=
    mul_le_mul_of_nonneg_left (by gcongr) hK
  have h2 : L * (min x lo - lo) ≤ L * (min y lo - lo) :=
    mul_le_mul_of_nonneg_left (by gcongr) hL
  linarith

theorem ramp_continuous (lo hi K L : ℝ) : Continuous (ramp lo hi K L) := by
  unfold ramp
  fun_prop

/-- **The interaction of two channels is not an ordinal quantity.** Take any two-channel effect that rises strictly
whenever a channel is opened. For every real number `r` there is a continuous, strictly increasing recoding `f` of the
scale under which the interaction (the dividend of the pair) equals `r`. In particular a positive (synergy), zero, or
negative (redundancy) interaction can each be produced from the same ranking of the four cells; only the cell ranking
(`cell_order_invariant`) is a scale-free conclusion. -/
theorem interaction_not_ordinal (v : Finset (Fin 2) → ℝ)
    (h0 : v ∅ < v {0}) (h1 : v ∅ < v {1}) (h0u : v {0} < v univ) (h1u : v {1} < v univ) (r : ℝ) :
    ∃ f : ℝ → ℝ, StrictMono f ∧ Continuous f ∧ dividend (f ∘ v) univ = r := by
  set lo := min (v {0}) (v {1}) with hlo
  set hi := max (v {0}) (v {1}) with hhi
  set D := dividend v univ with hD
  have hDv : D = v univ - v {0} - v {1} + v ∅ := dividend_univ_fin_two v
  have hlo_gt : v ∅ < lo := lt_min h0 h1
  have hhi_lt : hi < v univ := max_lt h0u h1u
  have hlohi : lo ≤ hi := min_le_max
  -- the recoding changes only the two extreme cells
  have key : ∀ K L : ℝ, dividend (ramp lo hi K L ∘ v) univ =
      D + K * (v univ - hi) - L * (lo - v ∅) := by
    intro K L
    rw [dividend_univ_fin_two, hDv]
    simp only [Function.comp, ramp]
    have e1 : max (v univ) hi = v univ := max_eq_left hhi_lt.le
    have e2 : min (v univ) lo = lo := min_eq_right (hlohi.trans hhi_lt.le)
    have e3 : max (v {0}) hi = hi := max_eq_right (le_max_left _ _)
    have e4 : min (v {0}) lo = lo := min_eq_right (min_le_left _ _)
    have e5 : max (v {1}) hi = hi := max_eq_right (le_max_right _ _)
    have e6 : min (v {1}) lo = lo := min_eq_right (min_le_right _ _)
    have e7 : max (v ∅) hi = hi := max_eq_right (hlo_gt.le.trans hlohi)
    have e8 : min (v ∅) lo = v ∅ := min_eq_left hlo_gt.le
    rw [e1, e2, e3, e4, e5, e6, e7, e8]
    ring
  rcases le_total D r with h | h
  · refine ⟨ramp lo hi ((r - D) / (v univ - hi)) 0,
      ramp_strictMono lo hi (div_nonneg (by linarith) (by linarith)) le_rfl,
      ramp_continuous _ _ _ _, ?_⟩
    rw [key, div_mul_cancel₀ _ (by linarith)]
    ring
  · refine ⟨ramp lo hi 0 ((D - r) / (lo - v ∅)),
      ramp_strictMono lo hi le_rfl (div_nonneg (by linarith) (by linarith)),
      ramp_continuous _ _ _ _, ?_⟩
    rw [key, div_mul_cancel₀ _ (by linarith)]
    ring

/-- **Sign flip.** In particular, for an effect that rises strictly as channels open, some strictly increasing recoding
reports synergy and another reports redundancy. -/
theorem interaction_sign_not_ordinal (v : Finset (Fin 2) → ℝ)
    (h0 : v ∅ < v {0}) (h1 : v ∅ < v {1}) (h0u : v {0} < v univ) (h1u : v {1} < v univ) :
    (∃ f : ℝ → ℝ, StrictMono f ∧ 0 < dividend (f ∘ v) univ) ∧
      (∃ f : ℝ → ℝ, StrictMono f ∧ dividend (f ∘ v) univ < 0) := by
  obtain ⟨f, hf, -, hf1⟩ := interaction_not_ordinal v h0 h1 h0u h1u 1
  obtain ⟨g, hg, -, hg1⟩ := interaction_not_ordinal v h0 h1 h0u h1u (-1)
  exact ⟨⟨f, hf, by rw [hf1]; norm_num⟩, ⟨g, hg, by rw [hg1]; norm_num⟩⟩

end Channels

end
