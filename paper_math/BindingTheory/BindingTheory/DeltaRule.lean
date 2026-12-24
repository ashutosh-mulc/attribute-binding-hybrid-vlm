import Mathlib

/-!
# The gated delta rule: what a block of tokens writes, and what it cannot erase

One head of a Gated DeltaNet layer keeps a state `S : E →L[ℝ] F` (keys `E`, values `F`). A token with unit key `k`,
value `v`, decay `α ∈ (0,1)` and writing strength `β ∈ (0,1)` updates it as (Qwen3.5, `torch_recurrent_gated_delta_rule`)
```
  S ↦ α S (I - β k kᵀ) + β v kᵀ,     read-out  o = S q.
```
We write `A = α (I - β k kᵀ)` (acting on keys and queries) and, for a block of tokens, `Φ = A₁ A₂ ⋯ Aₙ` (the
*transfer operator*) and `Γ = α₁ ⋯ αₙ` (the *total decay*).

Main results:
* `run_affine`, `run_sub`: the state after a block is affine in the state before it; two starting states that differ
  by `D` end up differing by exactly `D ∘ Φ`. So what a block inherits reaches every later read-out `S q` only
  through `D (Φ q)`.
* `transfer_apply_of_orth`: along every direction orthogonal to all the block's keys, `Φ` is multiplication by `Γ`: the
  block cannot erase the inherited state there, only decay it.
* `norm_trans_sq` (the erasure identity) and `norm_transfer_eq_iff`: a step removes exactly
  `α² β (2-β) ⟨k, x⟩²` of the squared norm of `x`; the inherited state's influence along `q` survives at full
  (decayed) strength iff `q` is orthogonal to every key written since.
* `run_replicate_key`, `replicate_overwrite`: a token repeated `n` times drives the state's value at its key to a
  limit that does not depend on the inherited state, at rate `λⁿ`, `λ = α(1-β)` (overwrite; idempotent writing).
* `transfer_codebook`: keys drawn from an orthonormal codebook, interleaved in any order: each code direction is
  multiplied by `Γ ∏ (1-β)` over the tokens that wrote it.
* `write_eq_zero_of_orth`, `finrank_untouched`: a block writes nothing outside the span of its keys, and in a
  `d`-dimensional key space at least `d - n` directions are untouched by a block of `n` tokens.
-/

open RealInnerProductSpace

namespace DeltaRule

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- One token of a Gated DeltaNet head. -/
structure Tok (E F : Type*) where
  k : E
  v : F
  α : ℝ
  β : ℝ

/-- The gates of the implementation: unit key, `α ∈ (0,1]`... we only need `0 ≤ α`, `0 ≤ β ≤ 2` for the bounds. -/
def Tok.Admissible (t : Tok E F) : Prop := ‖t.k‖ = 1 ∧ 0 ≤ t.α ∧ 0 ≤ t.β ∧ t.β ≤ 2

/-- Strictly erasing gates: `α > 0` and `0 < β < 2` (Qwen3.5: `α = exp(g) ∈ (0,1)`, `β = sigmoid(b) ∈ (0,1)`). -/
def Tok.Strict (t : Tok E F) : Prop := ‖t.k‖ = 1 ∧ 0 < t.α ∧ 0 < t.β ∧ t.β < 2

/-- The key-side transition `A = α (I - β k kᵀ)`. -/
noncomputable def trans (t : Tok E F) : E →L[ℝ] E :=
  t.α • (ContinuousLinearMap.id ℝ E - t.β • (innerSL ℝ t.k).smulRight t.k)

/-- The write `β v kᵀ`. -/
noncomputable def write (t : Tok E F) : E →L[ℝ] F := t.β • (innerSL ℝ t.k).smulRight t.v

/-- One step of the gated delta rule. -/
noncomputable def step (t : Tok E F) (S : E →L[ℝ] F) : E →L[ℝ] F := S.comp (trans t) + write t

/-- Run a block of tokens, first to last. -/
noncomputable def run (ts : List (Tok E F)) (S : E →L[ℝ] F) : E →L[ℝ] F := ts.foldl (fun S t => step t S) S

/-- The transfer operator `Φ = A₁ A₂ ⋯ Aₙ`. -/
noncomputable def transfer : List (Tok E F) → (E →L[ℝ] E)
  | [] => ContinuousLinearMap.id ℝ E
  | t :: ts => (trans t).comp (transfer ts)

/-- The total decay `Γ = α₁ ⋯ αₙ`. -/
def decay (ts : List (Tok E F)) : ℝ := (ts.map Tok.α).prod

/-! ## One step -/

set_option linter.unusedSectionVars false in
theorem trans_apply (t : Tok E F) (x : E) : trans t x = t.α • (x - (t.β * ⟪t.k, x⟫) • t.k) := by
  simp [trans, smul_smul]

theorem step_apply (t : Tok E F) (S : E →L[ℝ] F) (x : E) :
    step t S x = t.α • S (x - (t.β * ⟪t.k, x⟫) • t.k) + (t.β * ⟪t.k, x⟫) • t.v := by
  simp [step, write, trans_apply, smul_smul]

theorem trans_apply_of_orth (t : Tok E F) {x : E} (hx : ⟪t.k, x⟫ = 0) : trans t x = t.α • x := by
  simp [trans_apply, hx]

theorem trans_apply_key (t : Tok E F) (hk : ‖t.k‖ = 1) : trans t t.k = (t.α * (1 - t.β)) • t.k := by
  rw [trans_apply, real_inner_self_eq_norm_sq, hk, one_pow, mul_one, mul_smul, sub_smul, one_smul]

/-- `A` is self-adjoint. -/
theorem inner_trans_left (t : Tok E F) (x y : E) : ⟪trans t x, y⟫ = ⟪x, trans t y⟫ := by
  rw [trans_apply, trans_apply, real_inner_smul_left, real_inner_smul_right, inner_sub_left,
    inner_sub_right, real_inner_smul_left, real_inner_smul_right, real_inner_comm x t.k]
  ring

/-- One step of erasure without the decay: for a unit key `k`, `‖y - β ⟨k, y⟩ k‖² = ‖y‖² - β (2 - β) ⟨k, y⟩²`. -/
theorem norm_sub_key_sq {k : E} (hk : ‖k‖ = 1) (β : ℝ) (y : E) :
    ‖y - (β * ⟪k, y⟫) • k‖ ^ 2 = ‖y‖ ^ 2 - β * (2 - β) * ⟪k, y⟫ ^ 2 := by
  rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, real_inner_comm, Real.norm_eq_abs, mul_pow,
    sq_abs, hk]
  ring

/-- **Erasure identity.** One step removes exactly `α² β (2 - β) ⟨k, x⟩²` from `α² ‖x‖²`. -/
theorem norm_trans_sq (t : Tok E F) (hk : ‖t.k‖ = 1) (x : E) :
    ‖trans t x‖ ^ 2 = t.α ^ 2 * (‖x‖ ^ 2 - t.β * (2 - t.β) * ⟪t.k, x⟫ ^ 2) := by
  rw [trans_apply, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, norm_sub_key_sq hk]

theorem norm_trans_le (t : Tok E F) (ht : t.Admissible) (x : E) : ‖trans t x‖ ≤ t.α * ‖x‖ := by
  obtain ⟨hk, hα, hβ0, hβ2⟩ := ht
  have hc : 0 ≤ t.β * (2 - t.β) * ⟪t.k, x⟫ ^ 2 :=
    mul_nonneg (mul_nonneg hβ0 (by linarith)) (sq_nonneg _)
  have h2 : ‖trans t x‖ ^ 2 ≤ (t.α * ‖x‖) ^ 2 := by
    rw [norm_trans_sq t hk x, mul_pow]
    exact mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg _)
  exact (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hα (norm_nonneg _))).1 h2

/-! ## Blocks -/

theorem run_nil (S : E →L[ℝ] F) : run ([] : List (Tok E F)) S = S := rfl

theorem run_cons (t : Tok E F) (ts : List (Tok E F)) (S : E →L[ℝ] F) :
    run (t :: ts) S = run ts (step t S) := rfl

omit [NormedAddCommGroup F] [NormedSpace ℝ F] in
theorem transfer_nil : transfer ([] : List (Tok E F)) = ContinuousLinearMap.id ℝ E := rfl

omit [NormedAddCommGroup F] [NormedSpace ℝ F] in
theorem transfer_cons (t : Tok E F) (ts : List (Tok E F)) :
    transfer (t :: ts) = (trans t).comp (transfer ts) := rfl

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F] in
theorem decay_nil : decay ([] : List (Tok E F)) = 1 := rfl

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F] in
theorem decay_cons (t : Tok E F) (ts : List (Tok E F)) : decay (t :: ts) = t.α * decay ts := by
  simp [decay]

theorem run_append (ts us : List (Tok E F)) (S : E →L[ℝ] F) : run (ts ++ us) S = run us (run ts S) := by
  simp [run, List.foldl_append]

set_option linter.unusedSectionVars false in
theorem transfer_append (ts us : List (Tok E F)) :
    transfer (ts ++ us) = (transfer ts).comp (transfer us) := by
  induction ts with
  | nil => simp [transfer_nil]
  | cons t ts ih =>
    rw [List.cons_append, transfer_cons, transfer_cons, ih, ContinuousLinearMap.comp_assoc]

/-- **Affine response.** The state after a block is the inherited state seen through `Φ`, plus what the block
writes from an empty state. -/
theorem run_affine (ts : List (Tok E F)) (S : E →L[ℝ] F) : run ts S = S.comp (transfer ts) + run ts 0 := by
  induction ts generalizing S with
  | nil => simp [run_nil, transfer_nil]
  | cons t ts ih =>
    rw [run_cons, run_cons, ih, ih (step t 0), transfer_cons]
    simp only [step, ContinuousLinearMap.zero_comp, zero_add, ContinuousLinearMap.add_comp,
      ContinuousLinearMap.comp_assoc]
    abel

/-- Two inherited states that differ by `D` end up differing by exactly `D ∘ Φ`. -/
theorem run_sub (ts : List (Tok E F)) (S S' : E →L[ℝ] F) :
    run ts S - run ts S' = (S - S').comp (transfer ts) := by
  rw [run_affine ts S, run_affine ts S', ContinuousLinearMap.sub_comp]
  abel

/-- Orthogonal to all keys, the transfer operator is the total decay. -/
theorem transfer_apply_of_orth (ts : List (Tok E F)) {x : E} (hx : ∀ t ∈ ts, ⟪t.k, x⟫ = 0) :
    transfer ts x = decay ts • x := by
  induction ts with
  | nil => simp [transfer_nil, decay_nil]
  | cons t ts ih =>
    rw [List.forall_mem_cons] at hx
    rw [transfer_cons, ContinuousLinearMap.comp_apply, ih hx.2, map_smul, trans_apply_of_orth t hx.1,
      smul_smul, decay_cons, mul_comm]

set_option linter.unusedSectionVars false in
theorem decay_nonneg (ts : List (Tok E F)) (h : ∀ t ∈ ts, 0 ≤ t.α) : 0 ≤ decay ts := by
  apply List.prod_nonneg
  intro a ha
  obtain ⟨t, ht, rfl⟩ := List.mem_map.1 ha
  exact h t ht

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F] in
theorem decay_pos (ts : List (Tok E F)) (h : ∀ t ∈ ts, 0 < t.α) : 0 < decay ts := by
  apply List.prod_pos
  intro a ha
  obtain ⟨t, ht, rfl⟩ := List.mem_map.1 ha
  exact h t ht

theorem norm_transfer_le (ts : List (Tok E F)) (h : ∀ t ∈ ts, t.Admissible) (x : E) :
    ‖transfer ts x‖ ≤ decay ts * ‖x‖ := by
  induction ts with
  | nil => simp [transfer_nil, decay_nil]
  | cons t ts ih =>
    rw [List.forall_mem_cons] at h
    calc ‖transfer (t :: ts) x‖ = ‖trans t (transfer ts x)‖ := rfl
      _ ≤ t.α * ‖transfer ts x‖ := norm_trans_le t h.1 _
      _ ≤ t.α * (decay ts * ‖x‖) := mul_le_mul_of_nonneg_left (ih h.2) h.1.2.1
      _ = decay (t :: ts) * ‖x‖ := by rw [decay_cons, mul_assoc]

/-- The change of any later read-out caused by a change `S - S'` of the inherited state is at most
`Γ ‖S - S'‖ ‖q‖`. -/
theorem readout_sub_le (ts : List (Tok E F)) (h : ∀ t ∈ ts, t.Admissible) (S S' : E →L[ℝ] F) (q : E) :
    ‖run ts S q - run ts S' q‖ ≤ decay ts * ‖S - S'‖ * ‖q‖ := by
  rw [← sub_apply, run_sub, ContinuousLinearMap.comp_apply]
  calc ‖(S - S') (transfer ts q)‖ ≤ ‖S - S'‖ * ‖transfer ts q‖ := ContinuousLinearMap.le_opNorm _ _
    _ ≤ ‖S - S'‖ * (decay ts * ‖q‖) :=
        mul_le_mul_of_nonneg_left (norm_transfer_le ts h q) (norm_nonneg _)
    _ = decay ts * ‖S - S'‖ * ‖q‖ := by ring

/-- **What a block cannot erase.** Split a query `q = q₁ + q₂` with `q₂` orthogonal to every key of the block. The
inherited difference reaches the read-out as `Γ D q₂` (only decayed) plus `D (Φ q₁)`. -/
theorem readout_split (ts : List (Tok E F)) (S S' : E →L[ℝ] F) (q₁ q₂ : E) (h₂ : ∀ t ∈ ts, ⟪t.k, q₂⟫ = 0) :
    run ts S (q₁ + q₂) - run ts S' (q₁ + q₂) =
      decay ts • (S - S') q₂ + (S - S') (transfer ts q₁) := by
  rw [← sub_apply, run_sub, ContinuousLinearMap.comp_apply, map_add, transfer_apply_of_orth ts h₂, map_add,
    map_smul, add_comm]

theorem step_apply_of_orth (t : Tok E F) (S : E →L[ℝ] F) {x : E} (hx : ⟪t.k, x⟫ = 0) :
    step t S x = t.α • S x := by
  simp [step_apply, hx]

/-- `run_apply_of_orth` with the inherited state last, so that it can vary along the induction. -/
theorem run_apply_of_orth_aux (ts : List (Tok E F)) {x : E} (hx : ∀ t ∈ ts, ⟪t.k, x⟫ = 0)
    (S : E →L[ℝ] F) : run ts S x = decay ts • S x := by
  induction ts generalizing S with
  | nil => simp [run_nil, decay_nil]
  | cons t ts ih =>
    rw [List.forall_mem_cons] at hx
    rw [run_cons, ih hx.2, step_apply_of_orth t S hx.1, smul_smul, decay_cons, mul_comm]

/-- A block writes nothing along directions orthogonal to all its keys. -/
theorem write_eq_zero_of_orth (ts : List (Tok E F)) {x : E} (hx : ∀ t ∈ ts, ⟪t.k, x⟫ = 0) :
    run ts 0 x = 0 := by
  rw [run_apply_of_orth_aux ts hx, zero_apply, smul_zero]

/-- Outside the span of its keys, a block only decays the inherited state. -/
theorem run_apply_of_orth (ts : List (Tok E F)) (S : E →L[ℝ] F) {x : E} (hx : ∀ t ∈ ts, ⟪t.k, x⟫ = 0) :
    run ts S x = decay ts • S x := by
  exact run_apply_of_orth_aux ts hx S

omit [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F] in
theorem Tok.Strict.admissible {t : Tok E F} (ht : t.Strict) : t.Admissible :=
  ⟨ht.1, ht.2.1.le, ht.2.2.1.le, ht.2.2.2.le⟩

/-- **Equality case of erasure.** With strictly erasing gates, the inherited state's influence along `x` survives at
full decayed strength iff `x` is orthogonal to every key of the block. -/
theorem norm_transfer_eq_iff (ts : List (Tok E F)) (h : ∀ t ∈ ts, t.Strict) (x : E) :
    ‖transfer ts x‖ = decay ts * ‖x‖ ↔ ∀ t ∈ ts, ⟪t.k, x⟫ = 0 := by
  constructor
  · intro hx
    induction ts with
    | nil => simp
    | cons t ts ih =>
      rw [List.forall_mem_cons] at h
      obtain ⟨⟨hk, hα, hβ0, hβ2⟩, hts⟩ := h
      -- `y` is what the rest of the block makes of `x`; the first token then acts on `y`.
      set y := transfer ts x with hy_def
      have hD : 0 < decay ts := decay_pos ts fun t' ht' => (hts t' ht').2.1
      have hle : ‖y‖ ≤ decay ts * ‖x‖ :=
        norm_transfer_le ts (fun t' ht' => (hts t' ht').admissible) x
      have hx' : ‖trans t y‖ = t.α * (decay ts * ‖x‖) := by
        rw [← mul_assoc, ← decay_cons]
        exact hx
      have hc : 0 < t.β * (2 - t.β) := mul_pos hβ0 (by linarith)
      -- the erasure identity, with `α² ≠ 0` cancelled
      have key : (decay ts * ‖x‖) ^ 2 = ‖y‖ ^ 2 - t.β * (2 - t.β) * ⟪t.k, y⟫ ^ 2 := by
        have hα2 : t.α ^ 2 ≠ 0 := by positivity
        apply mul_left_cancel₀ hα2
        rw [← norm_trans_sq t hk y, hx']
        ring
      have hy2 : ‖y‖ ^ 2 ≤ (decay ts * ‖x‖) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hle 2
      -- so nothing was erased by the first token, and the rest of the block kept full norm
      have hI : t.β * (2 - t.β) * ⟪t.k, y⟫ ^ 2 = 0 :=
        le_antisymm (by linarith) (mul_nonneg hc.le (sq_nonneg _))
      have hyn : ‖y‖ = decay ts * ‖x‖ :=
        (sq_eq_sq₀ (norm_nonneg _) (mul_nonneg hD.le (norm_nonneg _))).1 (by linarith)
      have hrest : ∀ t' ∈ ts, ⟪t'.k, x⟫ = 0 := ih hts hyn
      have hyx : y = decay ts • x := transfer_apply_of_orth ts hrest
      have hky : ⟪t.k, y⟫ = 0 :=
        (pow_eq_zero_iff two_ne_zero).1 ((mul_eq_zero.1 hI).resolve_left hc.ne')
      rw [hyx, real_inner_smul_right] at hky
      rw [List.forall_mem_cons]
      exact ⟨(mul_eq_zero.1 hky).resolve_left hD.ne', hrest⟩
  · intro hx
    rw [transfer_apply_of_orth ts hx, norm_smul, Real.norm_eq_abs,
      abs_of_nonneg (decay_nonneg ts fun t ht => (h t ht).2.1.le)]

/-- The transfer operator maps every subspace containing all keys of the block into itself. -/
theorem transfer_mem_of_keys_mem (V : Submodule ℝ E) (ts : List (Tok E F)) (hV : ∀ t ∈ ts, t.k ∈ V)
    {x : E} (hx : x ∈ V) : transfer ts x ∈ V := by
  induction ts with
  | nil => simpa [transfer_nil] using hx
  | cons t ts ih =>
    rw [List.forall_mem_cons] at hV
    rw [transfer_cons, ContinuousLinearMap.comp_apply, trans_apply]
    exact V.smul_mem _ (V.sub_mem (ih hV.2) (V.smul_mem _ hV.1))

/-- The span of the keys is invariant under the transfer operator. -/
theorem transfer_mem_span (ts : List (Tok E F)) {x : E}
    (hx : x ∈ Submodule.span ℝ (Set.range fun t : {t // t ∈ ts} => t.1.k)) :
    transfer ts x ∈ Submodule.span ℝ (Set.range fun t : {t // t ∈ ts} => t.1.k) := by
  exact transfer_mem_of_keys_mem (Submodule.span ℝ (Set.range fun t : {t // t ∈ ts} => t.1.k)) ts
    (fun t ht => Submodule.subset_span ⟨⟨t, ht⟩, rfl⟩) hx

set_option linter.unusedSectionVars false in
/-- In a `d`-dimensional key space, at least `d - n` directions are orthogonal to all keys of a block of `n`
tokens: such a block cannot overwrite them. -/
theorem finrank_untouched [FiniteDimensional ℝ E] (ts : List (Tok E F)) :
    Module.finrank ℝ E - ts.length ≤
      Module.finrank ℝ (Submodule.span ℝ (Set.range fun t : {t // t ∈ ts} => t.1.k))ᗮ := by
  classical
  -- the key set is the (finite) image of the block under `Tok.k`
  have hset : (Set.range fun t : {t // t ∈ ts} => t.1.k) = ↑((ts.map Tok.k).toFinset) := by
    ext x
    simp [eq_comm]
  have h1 := Submodule.finrank_add_finrank_orthogonal
    (Submodule.span ℝ (Set.range fun t : {t // t ∈ ts} => t.1.k))
  have h2 : Module.finrank ℝ (Submodule.span ℝ (Set.range fun t : {t // t ∈ ts} => t.1.k)) ≤ ts.length := by
    rw [hset]
    calc Module.finrank ℝ (Submodule.span ℝ (↑((ts.map Tok.k).toFinset) : Set E))
        ≤ (ts.map Tok.k).toFinset.card := finrank_span_finset_le_card _
      _ ≤ (ts.map Tok.k).length := List.toFinset_card_le _
      _ = ts.length := List.length_map _
  omega

/-! ## Overwriting -/

theorem step_apply_key (t : Tok E F) (hk : ‖t.k‖ = 1) (S : E →L[ℝ] F) :
    step t S t.k = (t.α * (1 - t.β)) • S t.k + t.β • t.v := by
  rw [step_apply, real_inner_self_eq_norm_sq, hk, one_pow, mul_one, map_sub, map_smul]
  module

/-- **A repeated token.** After `n` copies of one token, the state at the token's key is `λⁿ S k + c v` with
`λ = α(1-β)` and `c = β (1 + λ + ⋯ + λⁿ⁻¹)`, and orthogonally to the key the state is only decayed by `αⁿ`. -/
theorem run_replicate_key (t : Tok E F) (hk : ‖t.k‖ = 1) (n : ℕ) (S : E →L[ℝ] F) :
    run (List.replicate n t) S t.k =
      (t.α * (1 - t.β)) ^ n • S t.k + (t.β * ∑ j ∈ Finset.range n, (t.α * (1 - t.β)) ^ j) • t.v := by
  induction n generalizing S with
  | zero => simp [run_nil]
  | succ n ih =>
    rw [List.replicate_succ, run_cons, ih, step_apply_key t hk, Finset.sum_range_succ]
    module

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F] in
theorem decay_replicate (t : Tok E F) (n : ℕ) : decay (List.replicate n t) = t.α ^ n := by
  simp [decay, List.map_replicate, List.prod_replicate]

theorem run_replicate_orth (t : Tok E F) (n : ℕ) (S : E →L[ℝ] F) {x : E} (hx : ⟪t.k, x⟫ = 0) :
    run (List.replicate n t) S x = t.α ^ n • S x := by
  rw [run_apply_of_orth _ S (fun t' ht' => by rw [List.eq_of_mem_replicate ht']; exact hx),
    decay_replicate]

/-- **Overwrite.** Along the repeated key, two different inherited states are brought together at rate `λⁿ`:
what the block leaves there does not depend on what it inherited, up to `λⁿ`. -/
theorem replicate_overwrite (t : Tok E F) (hk : ‖t.k‖ = 1) (n : ℕ) (S S' : E →L[ℝ] F) :
    run (List.replicate n t) S t.k - run (List.replicate n t) S' t.k =
      (t.α * (1 - t.β)) ^ n • (S t.k - S' t.k) := by
  rw [run_replicate_key t hk n S, run_replicate_key t hk n S', smul_sub]
  abel

open Classical in
/-- **Orthonormal codebook.** If every key of the block is either the unit vector `e` or orthogonal to it, then `e`
is an eigenvector of the transfer operator, with eigenvalue `Γ ∏ (1 - β)` over the tokens whose key is `e`. -/
theorem transfer_codebook (ts : List (Tok E F)) (e : E) (he : ‖e‖ = 1)
    (hk : ∀ t ∈ ts, t.k = e ∨ ⟪t.k, e⟫ = 0) :
    transfer ts e = (ts.map fun t => if t.k = e then t.α * (1 - t.β) else t.α).prod • e := by
  induction ts with
  | nil => simp [transfer_nil]
  | cons t ts ih =>
    rw [List.forall_mem_cons] at hk
    rw [transfer_cons, ContinuousLinearMap.comp_apply, ih hk.2, map_smul, List.map_cons, List.prod_cons]
    by_cases hte : t.k = e
    · -- a token that writes `e` scales it by `α (1 - β)`
      have h1 : trans t e = (t.α * (1 - t.β)) • e := by
        have := trans_apply_key t (hte ▸ he)
        rwa [hte] at this
      rw [ite_eq_left hte, h1, smul_smul, mul_comm]
    · -- a token whose key is orthogonal to `e` only decays it
      rw [ite_eq_right hte, trans_apply_of_orth t (hk.1.resolve_left hte), smul_smul, mul_comm]

end DeltaRule
