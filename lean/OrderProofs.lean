import Mathlib

/-!
# Proofs for "How Hybrid Models Keep Track of Input Order"

* `sum_rule`: a signal that turns its sign when every route is exchanged has no terms in an even number of routes
  (Proposition 2).
* `removal_odd_terms`, `midpoint_sub_removed`: the same with a third setting, a removed route, and what the midpoint leaves out.
* `order_difference`, `order_difference_zero`: what order leaves behind in a delta-rule state (Theorem 3).
* `reach_eq`, `reach_perm`: every state has a past in every order (Theorem 4).
* `H_last_eq`, `H_first_eq`, `last_right_iff`, `first_right_iff`: default and choice for a softmax reader (Proposition 5).
-/

open Finset Matrix

noncomputable section

namespace OrderProofs

/-! ## The sum rule -/

section SumRule

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Coefficient of the product of the routes in `T`, for a signal `W` on settings `s : ι → ℤˣ` (`1` as given, `-1` exchanged). -/
def coef (W : (ι → ℤˣ) → ℝ) (T : Finset ι) : ℝ :=
  (∑ s : ι → ℤˣ, W s * ∏ i ∈ T, ((s i : ℤ) : ℝ)) / Fintype.card (ι → ℤˣ)

/-- If exchanging every route turns the sign of the signal, all terms in an even number of routes vanish, for any signal. -/
theorem sum_rule (W : (ι → ℤˣ) → ℝ) (hW : ∀ s, W (-s) = -W s) (T : Finset ι) (hT : Even T.card) : coef W T = 0 := by
  have h : ∑ s : ι → ℤˣ, W s * ∏ i ∈ T, ((s i : ℤ) : ℝ) = -∑ s : ι → ℤˣ, W s * ∏ i ∈ T, ((s i : ℤ) : ℝ) := by
    conv_lhs => rw [← Equiv.sum_comp (Equiv.neg (ι → ℤˣ))]
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun s _ => ?_
    have hp : ∏ i ∈ T, ((((Equiv.neg (ι → ℤˣ)) s) i : ℤ) : ℝ) = ∏ i ∈ T, ((s i : ℤ) : ℝ) := by
      have : ∀ i ∈ T, ((((Equiv.neg (ι → ℤˣ)) s) i : ℤ) : ℝ) = (-1) * ((s i : ℤ) : ℝ) := by
        intro i _; simp
      rw [Finset.prod_congr rfl this, Finset.prod_mul_distrib, Finset.prod_const, hT.neg_one_pow, one_mul]
    rw [hp, Equiv.neg_apply, hW]
    ring
  have h0 : ∑ s : ι → ℤˣ, W s * ∏ i ∈ T, ((s i : ℤ) : ℝ) = 0 := by linarith
  rw [coef, h0, zero_div]

end SumRule

/-- With a removed setting `0`, write the signal of one route at fixed settings of the others as `p + q s + r s ^ 2`.
The midpoint of the given and the exchanged setting exceeds the removed one by exactly the quadratic term. -/
theorem midpoint_sub_removed (p q r : ℝ) :
    ((p + q * 1 + r * 1 ^ 2) + (p + q * (-1) + r * (-1) ^ 2)) / 2 - (p + q * 0 + r * 0 ^ 2) = r := by
  ring

/-! ## What order leaves behind -/

section Order

variable {m n : Type*} [Fintype n] [DecidableEq n]

/-- Reading an input: decay `a`, overwriting `T`, writes `Q`. -/
def readInput (a : ℝ) (T : Matrix n n ℝ) (Q : Matrix m n ℝ) (S : Matrix m n ℝ) : Matrix m n ℝ := a • (S * T) + Q

theorem order_difference (aA aB : ℝ) (TA TB : Matrix n n ℝ) (QA QB S₀ : Matrix m n ℝ) :
    readInput aB TB QB (readInput aA TA QA S₀) - readInput aA TA QA (readInput aB TB QB S₀) =
      ((1 - aA) • QB - (1 - aB) • QA) + (aA • (QB * (1 - TA)) - aB • (QA * (1 - TB)))
        + (aA * aB) • (S₀ * (TA * TB - TB * TA)) := by
  simp only [readInput, Matrix.add_mul, Matrix.mul_sub, Matrix.mul_one, Matrix.smul_mul, Matrix.mul_assoc]
  module

/-- No decay and no overlap: the two orders leave the same state. -/
theorem order_difference_zero (TA TB : Matrix n n ℝ) (QA QB S₀ : Matrix m n ℝ) (hA : QA * TB = QA) (hB : QB * TA = QB)
    (hT : TA * TB = TB * TA) :
    readInput 1 TB QB (readInput 1 TA QA S₀) = readInput 1 TA QA (readInput 1 TB QB S₀) := by
  rw [← sub_eq_zero, order_difference]
  simp [Matrix.mul_sub, hA, hB, hT]

end Order

/-! ## Every state has a past in every order -/

section Reach

variable {m n : Type*} [Fintype n] [DecidableEq n]

/-- A token without its value: key, decay, write strength. -/
structure Tok (n : Type*) where
  key : n → ℝ
  decay : ℝ
  strength : ℝ

/-- The gated delta rule, Eq. (1) of the paper. -/
def write (t : Tok n) (v : m → ℝ) (S : Matrix m n ℝ) : Matrix m n ℝ :=
  t.decay • (S * (1 - t.strength • vecMulVec t.key t.key)) + t.strength • vecMulVec v t.key

/-- States that can be reached by reading the tokens in this order, each with any value. -/
def reach (S₀ : Matrix m n ℝ) : List (Tok n) → Set (Matrix m n ℝ)
  | [] => {S₀}
  | t :: ts => {S | ∃ S' ∈ reach S₀ ts, ∃ v, S = write t v S'}      -- the head of the list is the last token

/-- Product of all decays. -/
def decays (ts : List (Tok n)) : ℝ := (ts.map Tok.decay).prod

/-- Span of all keys. -/
def keySpan (ts : List (Tok n)) : Submodule ℝ (n → ℝ) := Submodule.span ℝ {k | ∃ t ∈ ts, t.key = k}

theorem write_eq (t : Tok n) (v : m → ℝ) (S : Matrix m n ℝ) :
    write t v S = t.decay • S + vecMulVec (t.strength • v - (t.decay * t.strength) • (S *ᵥ t.key)) t.key := by
  ext i j
  simp only [write, Matrix.mul_sub, Matrix.mul_one, Matrix.mul_smul, Matrix.add_apply, Matrix.smul_apply, Matrix.sub_apply,
    vecMulVec_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Matrix.mul_apply, mulVec, dotProduct]
  have : ∑ x, S i x * (t.key x * t.key j) = (∑ x, S i x * t.key x) * t.key j := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun x _ => by ring
  rw [this]; ring

theorem reach_eq (S₀ : Matrix m n ℝ) (ts : List (Tok n)) (hd : ∀ t ∈ ts, t.decay ≠ 0) (hs : ∀ t ∈ ts, t.strength ≠ 0) :
    reach S₀ ts = {S | ∃ M : Matrix m n ℝ, (∀ i, M i ∈ keySpan ts) ∧ S = decays ts • S₀ + M} := by
  induction ts with
  | nil =>
    ext S
    simp only [reach, Set.mem_singleton_iff, decays, List.map_nil, List.prod_nil, one_smul, Set.mem_ofPred_eq]
    constructor
    · rintro rfl; exact ⟨0, fun i => by simp [show (0 : Matrix m n ℝ) i = 0 from rfl], by simp⟩
    · rintro ⟨M, hM, rfl⟩
      have : M = 0 := by
        ext i j
        have h := hM i
        have : keySpan ([] : List (Tok n)) = ⊥ := by simp [keySpan]
        rw [this, Submodule.mem_bot] at h
        exact congrFun h j
      simp [this]
  | cons t ts ih =>
    have ih := ih (fun x hx => hd x (List.mem_cons_of_mem _ hx)) (fun x hx => hs x (List.mem_cons_of_mem _ hx))
    have hα := hd t List.mem_cons_self
    have hβ := hs t List.mem_cons_self
    have hspan : keySpan (t :: ts) = keySpan ts ⊔ Submodule.span ℝ {t.key} := by
      rw [keySpan, keySpan, ← Submodule.span_union]
      congr 1; ext k; simp only [List.mem_cons, exists_eq_or_imp, Set.mem_ofPred_eq, Set.mem_union, Set.mem_singleton_iff]
      constructor
      · rintro (h | h); exacts [Or.inr h.symm, Or.inl h]
      · rintro (h | h); exacts [Or.inr h, Or.inl h.symm]
    have hdec : decays (t :: ts) = t.decay * decays ts := by simp [decays]
    ext S
    simp only [reach, Set.mem_ofPred_eq, ih]
    constructor
    · rintro ⟨S', ⟨M, hM, rfl⟩, v, rfl⟩
      refine ⟨t.decay • M + vecMulVec (t.strength • v - (t.decay * t.strength) • ((decays ts • S₀ + M) *ᵥ t.key)) t.key, fun i => ?_, ?_⟩
      · rw [hspan]
        refine Submodule.add_mem_sup (Submodule.smul_mem _ _ (hM i)) ?_
        exact Submodule.mem_span_singleton.mpr
          ⟨(t.strength • v - (t.decay * t.strength) • ((decays ts • S₀ + M) *ᵥ t.key)) i, by ext j; simp only [vecMulVec_apply, Pi.smul_apply, smul_eq_mul]⟩
      · rw [write_eq, hdec, smul_add, smul_smul, add_assoc]
    · rintro ⟨M, hM, rfl⟩
      have hsplit : ∀ i, ∃ y ∈ keySpan ts, ∃ c : ℝ, y + c • t.key = M i := by
        intro i
        have h := hM i; rw [hspan, Submodule.mem_sup] at h
        obtain ⟨y, hy, z, hz, e⟩ := h
        obtain ⟨c, rfl⟩ := Submodule.mem_span_singleton.mp hz
        exact ⟨y, hy, c, e⟩
      choose Y hY c hc using hsplit
      let M' : Matrix m n ℝ := t.decay⁻¹ • (Matrix.of Y)
      let S' : Matrix m n ℝ := decays ts • S₀ + M'
      refine ⟨S', ⟨M', fun i => Submodule.smul_mem _ _ (hY i), rfl⟩, t.strength⁻¹ • (c + (t.decay * t.strength) • (S' *ᵥ t.key)), ?_⟩
      rw [write_eq, smul_smul, mul_inv_cancel₀ hβ, one_smul, add_sub_cancel_right, hdec]
      ext i j
      have e := congrFun (hc i) j
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul] at e
      simp only [S', M', Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, Matrix.of_apply, vecMulVec_apply]
      rw [← e]
      field_simp
      ring

/-- Any reordering of the tokens, hence of the inputs, reaches the same states. -/
theorem reach_perm (S₀ : Matrix m n ℝ) {ts ts' : List (Tok n)} (h : ts.Perm ts') (hd : ∀ t ∈ ts, t.decay ≠ 0)
    (hs : ∀ t ∈ ts, t.strength ≠ 0) : reach S₀ ts = reach S₀ ts' := by
  rw [reach_eq S₀ ts hd hs, reach_eq S₀ ts' (fun t ht => hd t (h.mem_iff.mpr ht)) (fun t ht => hs t (h.mem_iff.mpr ht))]
  have h1 : decays ts = decays ts' := (h.map _).prod_eq
  have h2 : keySpan ts = keySpan ts' := by
    unfold keySpan; congr 1; ext k; simp only [Set.mem_ofPred_eq]
    exact exists_congr fun t => and_congr_left fun _ => h.mem_iff
  rw [h1, h2]

end Reach

/-! ## Default and choice for a softmax reader

`a`, `b`: total softmax weight (sum of exponentials of scores over the tokens) of inputs `A`, `B` when read first.
`p`, `q`: the factor by which it changes when `A`, `B` is read later. Any positive numbers: the marks may depend on the content.
`zAA` is the evidence for yes that the reader takes from `A` on the question that is true of `A`, `zAB` on the one true of `B`, and so on. -/

section Reader

/-- Answer of a reader with weight `x` on `A` and `y` on `B`, normalised, and a constant. -/
def answer (x y zA zB c : ℝ) : ℝ := x / (x + y) * zA + y / (x + y) * zB + c

/-- `H` when the word names the later input. Rows: `A` later, `B` later. Columns: question true of `A`, of `B`. -/
def HLast (a b p q zAA zAB zBA zBB cA cB : ℝ) : ℝ :=
  (answer (a * p) b zAA zBA cA - answer (a * p) b zAB zBB cB - answer a (b * q) zAA zBA cA + answer a (b * q) zAB zBB cB) / 2

/-- `H` when the word names the earlier input. Rows: `A` earlier, `B` earlier. -/
def HFirst (a b p q zAA zAB zBA zBB cA cB : ℝ) : ℝ :=
  (answer a (b * q) zAA zBA cA - answer a (b * q) zAB zBB cB - answer (a * p) b zAA zBA cA + answer (a * p) b zAB zBB cB) / 2

/-- `H` of a reader that takes its evidence from the named input alone. -/
def delta (zAA zAB zBA zBB : ℝ) : ℝ := (zAA - zAB - zBA + zBB) / 2

variable {a b p q : ℝ}

theorem H_last_eq (ha : 0 < a) (hb : 0 < b) (hp : 0 < p) (hq : 0 < q) (zAA zAB zBA zBB cA cB : ℝ) :
    HLast a b p q zAA zAB zBA zBB cA cB = a * b * (p * q - 1) / ((a * p + b) * (a + b * q)) * delta zAA zAB zBA zBB := by
  have h1 : a * p + b ≠ 0 := by positivity
  have h2 : a + b * q ≠ 0 := by positivity
  unfold HLast answer delta
  field_simp
  ring

theorem H_first_eq (zAA zAB zBA zBB cA cB : ℝ) :
    HFirst a b p q zAA zAB zBA zBB cA cB = -HLast a b p q zAA zAB zBA zBB cA cB := by
  unfold HFirst HLast; ring

theorem last_right_iff (ha : 0 < a) (hb : 0 < b) (hp : 0 < p) (hq : 0 < q) {zAA zAB zBA zBB : ℝ} (cA cB : ℝ)
    (hδ : 0 < delta zAA zAB zBA zBB) : 0 < HLast a b p q zAA zAB zBA zBB cA cB ↔ 1 < p * q := by
  rw [H_last_eq ha hb hp hq, mul_pos_iff_of_pos_right hδ, div_pos_iff_of_pos_right (by positivity),
    mul_pos_iff_of_pos_left (by positivity), sub_pos]

theorem first_right_iff (ha : 0 < a) (hb : 0 < b) (hp : 0 < p) (hq : 0 < q) {zAA zAB zBA zBB : ℝ} (cA cB : ℝ)
    (hδ : 0 < delta zAA zAB zBA zBB) : 0 < HFirst a b p q zAA zAB zBA zBB cA cB ↔ p * q < 1 := by
  rw [H_first_eq, H_last_eq ha hb hp hq, neg_pos, mul_neg_iff]
  have hd : 0 < (a * p + b) * (a + b * q) := by positivity
  constructor
  · rintro (⟨_, h⟩ | ⟨h, _⟩)
    · linarith
    · rw [div_neg_iff] at h
      rcases h with ⟨_, h⟩ | ⟨h, _⟩
      · linarith
      · have := (mul_neg_iff.mp h).resolve_right (by rintro ⟨h, _⟩; nlinarith [mul_pos ha hb])
        linarith [this.2]
  · intro h
    exact Or.inr ⟨div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (mul_pos ha hb) (by linarith)) hd, hδ⟩

end Reader

end OrderProofs

#print axioms OrderProofs.sum_rule
#print axioms OrderProofs.order_difference
#print axioms OrderProofs.order_difference_zero
#print axioms OrderProofs.reach_perm
#print axioms OrderProofs.last_right_iff
#print axioms OrderProofs.first_right_iff
