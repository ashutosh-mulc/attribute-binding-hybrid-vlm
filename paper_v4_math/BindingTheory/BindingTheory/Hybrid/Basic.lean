import Mathlib

/-!
# A causal model of a hybrid (recurrent + attention) decoder

This file defines an abstract hybrid decoder of the kind used by Qwen3.5: a stack of layers, each either

* a **recurrent** layer (Gated DeltaNet together with its short causal convolution): position-free; a token with
  hidden state `h` that receives the incoming state `σ` produces `step σ h = (σ', h')`, where `σ'` is the state it
  hands on and `h'` its output (residual connection, norms and MLP folded in); or
* an **attention** layer: the output for a token is `f h p M`, where `h` and `p` are the token's own hidden state and
  position and `M` is the multiset of (hidden state, position) pairs of the tokens it may attend to. Softmax attention
  with rotary positions, an output gate and grouped keys and values is of this form; so is anything that treats the
  visible tokens as an unordered collection of (content, position) pairs.

One forward pass is described by a `Wiring` over a finite set of tokens: each token's position, the token whose
outgoing recurrent state it receives (`src`; `none` means the layer's initial state), and the tokens its attention
may read (`vis`). The usual causal pass, a state rewind, a state swap and an attention mask are all wirings; this is
what lets us state the paper's interventions exactly.

The main result here is a **simulation lemma** (`forward_sim_gen`): if a map `φ` from the tokens of one pass to the
tokens of another preserves inputs, positions, recurrent sources and visible sets, then it preserves every hidden
state at every depth. Everything a token can learn about other tokens passes through its incoming recurrent state and
the (content, position) pairs it attends to; the lemma is the formal version of that sentence.
-/

namespace Hybrid

/-- One layer of a hybrid stack acting on hidden states `H`, with positions `P` and recurrent states `S`. -/
inductive Layer (H P S : Type*) where
  /-- A position-free recurrent layer with initial state `init`. -/
  | recur (init : S) (step : S → H → S × H)
  /-- An attention layer. -/
  | attn (f : H → P → Multiset (H × P) → H)

/-- The wiring of one forward pass over tokens `ι`: positions, recurrent sources and attention visibility.
`rank` is any measure that strictly decreases along recurrent sources (in practice: the token's index). -/
structure Wiring (ι P : Type*) where
  pos : ι → P
  src : ι → Option ι
  vis : ι → Finset ι
  rank : ι → ℕ
  src_lt : ∀ t s, src t = some s → rank s < rank t

variable {ι κ H P S : Type*}

/-- Run one recurrent layer: the (outgoing state, output) of token `t`. -/
def recOut (W : Wiring ι P) (init : S) (step : S → H → S × H) (inp : ι → H) (t : ι) : S × H :=
  step (match h : W.src t with
        | none => init
        | some s => (recOut W init step inp s).1) (inp t)
termination_by W.rank t
decreasing_by exact W.src_lt t s h

/-- Apply one layer to the hidden states of all tokens. -/
def applyLayer (W : Wiring ι P) : Layer H P S → (ι → H) → (ι → H)
  | .recur init step, inp => fun t => (recOut W init step inp t).2
  | .attn f, inp => fun t => f (inp t) (W.pos t) ((W.vis t).val.map fun s => (inp s, W.pos s))

/-- The hidden states after a stack of layers (applied first to last). -/
def forward (W : Wiring ι P) (ls : List (Layer H P S)) (x : ι → H) : ι → H :=
  ls.foldl (fun h L => applyLayer W L h) x

/-- Unfolding equation for `recOut`. -/
theorem recOut_eq (W : Wiring ι P) (init : S) (step : S → H → S × H) (inp : ι → H) (t : ι) :
    recOut W init step inp t =
      step ((W.src t).elim init (fun s => (recOut W init step inp s).1)) (inp t) := by
  rw [recOut]
  split <;> simp_all

@[simp] theorem forward_nil (W : Wiring ι P) (x : ι → H) : forward W ([] : List (Layer H P S)) x = x := rfl

theorem forward_append (W : Wiring ι P) (ls ms : List (Layer H P S)) (x : ι → H) :
    forward W (ls ++ ms) x = forward W ms (forward W ls x) := by
  simp [forward, List.foldl_append]

theorem forward_cons (W : Wiring ι P) (L : Layer H P S) (ls : List (Layer H P S)) (x : ι → H) :
    forward W (L :: ls) x = forward W ls (applyLayer W L x) := rfl

/-- A stack of one layer is that layer. -/
theorem forward_singleton (W : Wiring ι P) (L : Layer H P S) (x : ι → H) :
    forward W [L] x = applyLayer W L x := rfl

/-- The first `k + 1` layers are the first `k` layers followed by layer `k`. -/
theorem forward_take_succ (W : Wiring ι P) (ls : List (Layer H P S)) (x : ι → H) {k : ℕ}
    (hk : k < ls.length) :
    forward W (ls.take (k + 1)) x = applyLayer W ls[k] (forward W (ls.take k) x) := by
  rw [List.take_succ_eq_append_getElem hk, forward_append, forward_singleton]

/-- A layer is recurrent. -/
def Layer.IsRecur : Layer H P S → Prop
  | .recur _ _ => True
  | .attn _ => False

/-! ## The simulation lemma -/

/-- **Simulation, one recurrent layer.** If `φ` preserves recurrent sources on a set `D` of tokens closed under
sources, and the inputs agree on `D`, then the recurrent layer's (state, output) agree on `D`. -/
theorem recOut_sim (WA : Wiring ι P) (WB : Wiring κ P) (φ : κ → ι) (D : κ → Prop)
    (init : S) (step : S → H → S × H) (xA : ι → H) (xB : κ → H)
    (hDsrc : ∀ i s, D i → WB.src i = some s → D s)
    (hsrc : ∀ i, D i → WA.src (φ i) = (WB.src i).map φ)
    (hin : ∀ i, D i → xA (φ i) = xB i) :
    ∀ i, D i → recOut WA init step xA (φ i) = recOut WB init step xB i := by
  intro i
  -- strong induction on the rank of `i` in pass `B`
  obtain ⟨n, hn⟩ : ∃ n, WB.rank i = n := ⟨_, rfl⟩
  induction n using Nat.strong_induction_on generalizing i with
  | _ n ih =>
    intro hi
    rw [recOut_eq, recOut_eq WB, hsrc i hi, hin i hi]
    cases hs : WB.src i with
    | none => rfl
    | some s =>
      -- the incoming states agree: `s` has smaller rank and lies in `D`
      rw [Option.map_some, Option.elim_some, Option.elim_some,
        ih (WB.rank s) (hn ▸ WB.src_lt i s hs) s rfl (hDsrc i s hi hs)]

/-- **Simulation, one layer.** Suppose the hidden states entering a layer agree on all of `D`. Then the layer's
outputs agree on the simulated (not `fixed`) tokens of `D`, provided those tokens have corresponding recurrent sources
and visible sets, receive states only from simulated tokens of `D`, and attend only to tokens of `D`. -/
theorem applyLayer_sim (WA : Wiring ι P) (WB : Wiring κ P) (φ : κ → ι) (D fixed : κ → Prop)
    (L : Layer H P S) (hA : ι → H) (hB : κ → H)
    (hDsrc : ∀ i s, D i → ¬ fixed i → WB.src i = some s → D s ∧ ¬ fixed s)
    (hDvis : ∀ i s, D i → ¬ fixed i → s ∈ WB.vis i → D s)
    (hpos : ∀ i, D i → WA.pos (φ i) = WB.pos i)
    (hsrc : ∀ i, D i → ¬ fixed i → WA.src (φ i) = (WB.src i).map φ)
    (hvis : ∀ i, D i → ¬ fixed i → (WA.vis (φ i)).val = (WB.vis i).val.map φ)
    (hagree : ∀ i, D i → hA (φ i) = hB i) :
    ∀ i, D i → ¬ fixed i → applyLayer WA L hA (φ i) = applyLayer WB L hB i := by
  intro i hi hf
  cases L with
  | recur init step =>
    -- the simulated tokens of `D` are closed under recurrent sources
    have key := recOut_sim WA WB φ (fun j => D j ∧ ¬ fixed j) init step hA hB
      (fun j s hj hs => hDsrc j s hj.1 hj.2 hs) (fun j hj => hsrc j hj.1 hj.2)
      (fun j hj => hagree j hj.1) i ⟨hi, hf⟩
    simp only [applyLayer]
    rw [key]
  | attn f =>
    -- own state and position agree; the attended multisets agree pair by pair
    simp only [applyLayer]
    rw [hagree i hi, hpos i hi, hvis i hi hf, Multiset.map_map]
    congr 1
    refine Multiset.map_congr rfl (fun s hs => ?_)
    have hDs : D s := hDvis i s hi hf (Finset.mem_val.mp hs)
    simp only [Function.comp_apply, hagree s hDs, hpos s hDs]

/-- **Simulation lemma (general form).** Let `φ` map the tokens of pass `B` into the tokens of pass `A`, and let `D`
be a set of `B`-tokens. Tokens in `D` are either *simulated* (not `fixed`): their inputs, recurrent sources and
visible sets correspond under `φ`; or *fixed*: their hidden states are assumed to agree at every depth. Positions
agree on all of `D`. If simulated tokens only receive states from simulated tokens of `D` and only attend to tokens of
`D`, then hidden states agree on all of `D` at every depth. -/
theorem forward_sim_gen (WA : Wiring ι P) (WB : Wiring κ P) (φ : κ → ι) (D fixed : κ → Prop)
    (ls : List (Layer H P S)) (xA : ι → H) (xB : κ → H)
    (hDsrc : ∀ i s, D i → ¬ fixed i → WB.src i = some s → D s ∧ ¬ fixed s)
    (hDvis : ∀ i s, D i → ¬ fixed i → s ∈ WB.vis i → D s)
    (hin : ∀ i, D i → ¬ fixed i → xA (φ i) = xB i)
    (hpos : ∀ i, D i → WA.pos (φ i) = WB.pos i)
    (hsrc : ∀ i, D i → ¬ fixed i → WA.src (φ i) = (WB.src i).map φ)
    (hvis : ∀ i, D i → ¬ fixed i → (WA.vis (φ i)).val = (WB.vis i).val.map φ)
    (hfix : ∀ i, D i → fixed i → ∀ k ≤ ls.length,
      forward WA (ls.take k) xA (φ i) = forward WB (ls.take k) xB i) :
    ∀ k ≤ ls.length, ∀ i, D i → forward WA (ls.take k) xA (φ i) = forward WB (ls.take k) xB i := by
  intro k hk
  induction k with
  | zero =>
    intro i hi
    by_cases hf : fixed i
    · exact hfix i hi hf 0 hk
    · simp only [List.take_zero, forward_nil]
      exact hin i hi hf
  | succ k ih =>
    intro i hi
    by_cases hf : fixed i
    · exact hfix i hi hf (k + 1) hk
    · -- depth `k + 1` is layer `k` applied to depth `k`, where all of `D` agrees
      have hk' : k < ls.length := hk
      rw [forward_take_succ WA ls xA hk', forward_take_succ WB ls xB hk']
      exact applyLayer_sim WA WB φ D fixed ls[k] _ _ hDsrc hDvis hpos hsrc hvis
        (ih (Nat.le_of_succ_le hk)) i hi hf

/-- **Simulation lemma.** If `φ` preserves inputs, positions, recurrent sources and visible sets, it preserves the
output of the whole stack. -/
theorem forward_sim (WA : Wiring ι P) (WB : Wiring κ P) (φ : κ → ι) (ls : List (Layer H P S))
    (xA : ι → H) (xB : κ → H)
    (hin : ∀ i, xA (φ i) = xB i)
    (hpos : ∀ i, WA.pos (φ i) = WB.pos i)
    (hsrc : ∀ i, WA.src (φ i) = (WB.src i).map φ)
    (hvis : ∀ i, (WA.vis (φ i)).val = (WB.vis i).val.map φ) :
    ∀ i, forward WA ls xA (φ i) = forward WB ls xB i := by
  intro i
  -- the general form with every token in `D` and none fixed, at full depth
  have key := forward_sim_gen WA WB φ (fun _ => True) (fun _ => False) ls xA xB
    (fun _ _ _ _ _ => ⟨trivial, fun h => h⟩) (fun _ _ _ _ _ => trivial)
    (fun j _ _ => hin j) (fun j _ => hpos j) (fun j _ _ => hsrc j) (fun j _ _ => hvis j)
    (fun _ _ h => h.elim) ls.length le_rfl i trivial
  rwa [List.take_length] at key

/-- **Simulation through recurrent layers only.** In a stack of recurrent layers, attention visibility and positions
play no part: preserving inputs and recurrent sources on a source-closed set `D` preserves every hidden state on
`D`. -/
theorem forward_sim_recur (WA : Wiring ι P) (WB : Wiring κ P) (φ : κ → ι) (D : κ → Prop)
    (ls : List (Layer H P S)) (hrec : ∀ L ∈ ls, L.IsRecur) (xA : ι → H) (xB : κ → H)
    (hDsrc : ∀ i s, D i → WB.src i = some s → D s)
    (hsrc : ∀ i, D i → WA.src (φ i) = (WB.src i).map φ)
    (hin : ∀ i, D i → xA (φ i) = xB i) :
    ∀ i, D i → forward WA ls xA (φ i) = forward WB ls xB i := by
  induction ls generalizing xA xB with
  | nil => exact hin
  | cons L ls ih =>
    -- the head layer is recurrent, so it preserves agreement on `D`
    have hstep : ∀ i, D i → applyLayer WA L xA (φ i) = applyLayer WB L xB i := by
      intro i hi
      have hL : L.IsRecur := hrec L List.mem_cons_self
      cases L with
      | recur init step =>
        simp only [applyLayer]
        rw [recOut_sim WA WB φ D init step xA xB hDsrc hsrc hin i hi]
      | attn f => exact hL.elim
    intro i hi
    rw [forward_cons, forward_cons]
    exact ih (fun L' hL' => hrec L' (List.mem_cons_of_mem _ hL')) _ _ hstep i hi

end Hybrid
