import BindingTheory.Hybrid.Interface

/-!
# Running the suffix on an arbitrary interface: the meaning of mixed factorial cells

`Hybrid.Interface` compares two genuine forward passes. A factorial intervention cell usually *mixes* tensors from two
passes (for example, the question's incoming recurrent state from one pass and the image key-value entries from
another), and such a cell need not be the forward pass of any wiring. This file gives every such cell a formal meaning
and ties it to the genuine passes.

* `KVLayer`: a layer whose attention reads the tokens it attends to only through a key-value map `kv`, followed by a
  readout `g` of the query token's own (hidden state, position) and the multiset of key-value entries. Softmax
  attention (with rotary positions, an output gate and grouped keys and values) has this form, with `kv` the (key,
  value) pair. `KVLayer.toLayer` turns it into a `Layer` of `Hybrid.Basic`. Every `Layer` is a `KVLayer` with
  `kv = Prod.mk` (`Layer.toKV`, `Layer.toKV_toLayer`), so nothing is lost.
* `RankedShape.suffixRun`: the suffix's computation on its own. It takes the suffix's shape (with a rank that decreases
  along its internal recurrent sources), its inputs, the layer list and **any** interface sequence: for each layer and
  suffix token, an incoming recurrent state (read only for suffix tokens without an internal source, at recurrent
  layers) or a multiset of key-value entries of the tokens outside the cut (read at attention layers). Entries of the
  wrong kind are read as "nothing crosses": the layer's initial state, or no outside tokens.
* `forward_eq_suffixRun`: for a genuine pass, the suffix's hidden states at every depth equal `suffixRun` applied to
  that pass's own interface sequence (`Cut.ifaceSeq`).
* `suffixRun_congr`: the run reads nothing else than the entries just named.
* `Components`, `Components.cell`: an interface sequence split into components indexed by `J` (for example (layer,
  token) pairs, or finer); a factorial cell takes each component from pass `A` or pass `B`. `run_cell_all_left`,
  `run_cell_all_right`: the all-`A` cell is pass `A` and the all-`B` cell is pass `B`; `run_cell_eq_left`: so is any
  cell that takes from `B` only components on which the passes agree.
* `question_eq_questionRun`: the instance for the question of `Hybrid.Layout`. The question's hidden states are
  `questionRun` of its own inputs, the recurrent state entering its first token at each recurrent layer, and the
  multiset of key-value entries of its context at each attention layer. A mixed cell of the experiment is
  `questionRun` applied to tensors taken from different passes.

Caveat. A cell is defined here by what it feeds the suffix. Components that change how the tokens *before* the cut
are computed (for example the state the later image inherits from the earlier one) are not suffix-interface
components for the cut before the question; for those, cut earlier (make the later image part of the suffix).
-/

namespace Hybrid

variable {ι κ σ H P S K : Type*}

/-! ## Layers that read attended tokens through keys and values -/

/-- A layer whose attention reads attended tokens through the key-value map `kv` and computes its output with the
readout `g` from the query token's own hidden state and position and the multiset of key-value entries. -/
inductive KVLayer (H P S K : Type*) where
  /-- A position-free recurrent layer, as in `Layer.recur`. -/
  | recur (init : S) (step : S → H → S × H)
  /-- An attention layer with key-value map `kv` and readout `g`. -/
  | attn (kv : H → P → K) (g : H → P → Multiset K → H)

/-- The layer of `Hybrid.Basic` that a `KVLayer` computes. -/
def KVLayer.toLayer : KVLayer H P S K → Layer H P S
  | .recur init step => .recur init step
  | .attn kv g => .attn fun h p M => g h p (M.map fun q => kv q.1 q.2)

/-- Every layer is a key-value layer whose key-value entries are the (hidden state, position) pairs themselves. -/
def Layer.toKV : Layer H P S → KVLayer H P S (H × P)
  | .recur init step => .recur init step
  | .attn f => .attn Prod.mk f

theorem Layer.toKV_toLayer (L : Layer H P S) : L.toKV.toLayer = L := by
  cases L with
  | recur _ _ => rfl
  | attn f => simp [Layer.toKV, KVLayer.toLayer]

theorem Layer.map_toKV_toLayer (ls : List (Layer H P S)) : (ls.map Layer.toKV).map KVLayer.toLayer = ls := by
  simp [List.map_map, Function.comp_def, Layer.toKV_toLayer]

/-- A key-value layer reads attended tokens through its key-value map, in the sense of `Layer.ReadsVia`. -/
theorem KVLayer.readsVia (kv : H → P → K) (g : H → P → Multiset K → H) :
    (KVLayer.attn kv g : KVLayer H P S K).toLayer.ReadsVia kv := by
  intro h p M M' hM
  exact congrArg (g h p) hM

/-! ## The suffix run -/

/-- A suffix shape with a rank that decreases along the suffix's internal recurrent sources (in practice: the
token's index within the suffix). -/
structure RankedShape (σ P : Type*) extends Shape σ P where
  rank : σ → ℕ
  src_lt : ∀ s s', src s = some s' → rank s' < rank s

/-- The incoming state that an interface entry hands a suffix token at a recurrent layer with initial state `init`
(`init` if the entry hands no state). -/
def entryState (init : S) : Option S ⊕ Multiset K → S
  | .inl (some st) => st
  | _ => init

/-- The key-value entries of outside tokens that an interface entry hands a suffix token at an attention layer (none
if the entry hands no key-value entries). -/
def entryKV : Option S ⊕ Multiset K → Multiset K
  | .inr M => M
  | _ => 0

namespace RankedShape

variable (R : RankedShape σ P)

/-- One recurrent layer run on the suffix alone: suffix tokens without an internal source start from `cross s`, the
others from the outgoing state of their internal source. -/
def recRun (init : S) (step : S → H → S × H) (hS : σ → H) (cross : σ → S) (s : σ) : S × H :=
  step (match _h : R.src s with
        | none => cross s
        | some s' => (recRun init step hS cross s').1) (hS s)
termination_by R.rank s
decreasing_by exact R.src_lt s s' _h

theorem recRun_eq (init : S) (step : S → H → S × H) (hS : σ → H) (cross : σ → S) (s : σ) :
    R.recRun init step hS cross s =
      step ((R.src s).elim (cross s) (fun s' => (R.recRun init step hS cross s').1)) (hS s) := by
  rw [recRun]
  split <;> simp_all

/-- One layer run on the suffix alone, given the suffix's hidden states `hS` entering the layer and the interface
entries `e` of this layer. -/
def suffixLayer : KVLayer H P S K → (σ → H) → (σ → Option S ⊕ Multiset K) → σ → H
  | .recur init step, hS, e => fun s => (R.recRun init step hS (fun s' => entryState init (e s')) s).2
  | .attn kv g, hS, e => fun s =>
      g (hS s) (R.pos s) ((R.vis s).map (fun s' => kv (hS s') (R.pos s')) + entryKV (e s))

/-- **The suffix run.** The suffix's hidden states after the first `k` layers of `ls`, computed from the suffix's own
inputs `xS` and an arbitrary interface sequence `I` (`I k s` is what crosses the cut to suffix token `s` at layer `k`).
-/
def suffixRun (ls : List (KVLayer H P S K)) (xS : σ → H) (I : ℕ → σ → Option S ⊕ Multiset K) : ℕ → σ → H
  | 0 => xS
  | k + 1 =>
    match ls[k]? with
    | some L => R.suffixLayer L (suffixRun ls xS I k) (I k)
    | none => suffixRun ls xS I k

end RankedShape

/-! ## Genuine passes are runs on their own interface -/

/-- The interface of a cut at one key-value layer, as in `Cut.iface`, with the layer's own key-value map. -/
def Cut.kvIface {W : Wiring ι P} {sh : Shape σ P} (C : Cut W sh) :
    KVLayer H P S K → (ι → H) → σ → Option S ⊕ Multiset K
  | .recur init step, h, s => .inl ((sh.src s).elim (some (inState W init step h (C.emb s))) (fun _ => none))
  | .attn kv _, h, s => .inr ((C.out s).map fun t => kv (h t) (W.pos t))

/-- At an attention layer, `Cut.kvIface` is `Cut.iface` with the layer's key-value map. -/
theorem Cut.kvIface_attn {W : Wiring ι P} {sh : Shape σ P} (C : Cut W sh) (kv : H → P → K)
    (g : H → P → Multiset K → H) (h : ι → H) :
    C.kvIface (.attn kv g : KVLayer H P S K) h = C.iface kv (KVLayer.attn kv g : KVLayer H P S K).toLayer h := rfl

/-- At a recurrent layer, `Cut.kvIface` is `Cut.iface` (with any key-value map). -/
theorem Cut.kvIface_recur {W : Wiring ι P} {sh : Shape σ P} (C : Cut W sh) (kv : H → P → K) (init : S)
    (step : S → H → S × H) (h : ι → H) :
    C.kvIface (.recur init step : KVLayer H P S K) h = C.iface kv (.recur init step) h := rfl

/-- **The interface sequence of a genuine pass**: at each layer `k`, what crosses the cut when the pass `W` runs the
stack `ls` on inputs `x`. -/
def Cut.ifaceSeq {W : Wiring ι P} {sh : Shape σ P} (C : Cut W sh) (ls : List (KVLayer H P S K)) (x : ι → H)
    (k : ℕ) : σ → Option S ⊕ Multiset K :=
  match ls[k]? with
  | some L => C.kvIface L (forward W ((ls.map KVLayer.toLayer).take k) x)
  | none => fun _ => .inl none

section Genuine

variable {W : Wiring ι P} (R : RankedShape σ P)

/-- A genuine recurrent layer computes, on the suffix, the suffix run whose crossing states are the incoming states of
the suffix tokens without an internal source. -/
theorem recOut_eq_recRun (C : Cut W R.toShape) (init : S) (step : S → H → S × H) (h : ι → H) (cross : σ → S)
    (hcross : ∀ s, R.src s = none → cross s = inState W init step h (C.emb s)) :
    ∀ s, recOut W init step h (C.emb s) = R.recRun init step (h ∘ C.emb) cross s := by
  intro s
  -- strong induction on the rank of `s` in the suffix
  obtain ⟨n, hn⟩ : ∃ n, R.rank s = n := ⟨_, rfl⟩
  induction n using Nat.strong_induction_on generalizing s with
  | _ n ih =>
    rw [recOut_eq_inState, R.recRun_eq]
    congr 1
    cases hs : R.src s with
    | none => simp [hcross s hs]
    | some s' =>
      simp only [inState, C.src_eq s s' hs, Option.elim_some]
      rw [ih _ (hn ▸ R.src_lt s s' hs) s' rfl]

/-- **One layer.** A genuine layer computes, on the suffix, the suffix layer run on the pass's own interface. -/
theorem applyLayer_eq_suffixLayer (C : Cut W R.toShape) (L : KVLayer H P S K) (h : ι → H) (s : σ) :
    applyLayer W L.toLayer h (C.emb s) = R.suffixLayer L (h ∘ C.emb) (C.kvIface L h) s := by
  cases L with
  | recur init step =>
    simp only [KVLayer.toLayer, applyLayer, RankedShape.suffixLayer]
    rw [recOut_eq_recRun R C init step h (fun s' => entryState init (C.kvIface (.recur init step) h s'))
      (fun s' hs' => by simp [Cut.kvIface, hs', entryState])]
  | attn kv g =>
    simp only [KVLayer.toLayer, applyLayer, RankedShape.suffixLayer, Cut.kvIface, entryKV]
    rw [C.vis_eq, C.pos_eq]
    simp [Multiset.map_add, Multiset.map_map, C.pos_eq]

/-- **Genuine passes are suffix runs.** For any pass `W` with a cut `C` before the suffix, at every depth `k`, the
suffix's hidden states equal the suffix run on the suffix's own inputs and the pass's own interface sequence. -/
theorem forward_eq_suffixRun (C : Cut W R.toShape) (ls : List (KVLayer H P S K)) (x : ι → H) (k : ℕ) (s : σ) :
    forward W ((ls.map KVLayer.toLayer).take k) x (C.emb s) = R.suffixRun ls (x ∘ C.emb) (C.ifaceSeq ls x) k s := by
  induction k generalizing s with
  | zero => rfl
  | succ k ih =>
    have ih' : forward W ((ls.map KVLayer.toLayer).take k) x ∘ C.emb = R.suffixRun ls (x ∘ C.emb) (C.ifaceSeq ls x) k :=
      funext ih
    cases hk : ls[k]? with
    | none =>
      -- past the end of the stack nothing changes
      have hlen : ls.length ≤ k := List.getElem?_eq_none_iff.mp hk
      have htake : (ls.map KVLayer.toLayer).take (k + 1) = (ls.map KVLayer.toLayer).take k := by
        rw [List.take_of_length_le (by simp; omega), List.take_of_length_le (by simp; omega)]
      rw [htake, ih s]
      simp [RankedShape.suffixRun, hk]
    | some L =>
      obtain ⟨hlt, hL⟩ := List.getElem?_eq_some_iff.mp hk
      have hlt' : k < (ls.map KVLayer.toLayer).length := by simpa using hlt
      rw [forward_take_succ W _ x hlt', List.getElem_map, hL]
      simp only [RankedShape.suffixRun, hk]
      rw [← ih', applyLayer_eq_suffixLayer R C L _ s]
      simp [Cut.ifaceSeq, hk]

/-- **Genuine passes are suffix runs (any layers).** The same for a stack of plain `Layer`s, read through
`kv = Prod.mk`: interface entries at attention layers are the (hidden state, position) pairs of the outside tokens. -/
theorem forward_eq_suffixRun_layers (C : Cut W R.toShape) (ls : List (Layer H P S)) (x : ι → H) (k : ℕ) (s : σ) :
    forward W (ls.take k) x (C.emb s) =
      R.suffixRun (ls.map Layer.toKV) (x ∘ C.emb) (C.ifaceSeq (ls.map Layer.toKV) x) k s := by
  have key := forward_eq_suffixRun R C (ls.map Layer.toKV) x k s
  rwa [Layer.map_toKV_toLayer] at key

end Genuine

/-! ## What the run reads -/

/-- Two interface entries for layer `L` hand the suffix the same things: the same incoming states to the suffix tokens
without an internal source at a recurrent layer, the same outside key-value entries at an attention layer. -/
def KVLayer.SameRead (R : RankedShape σ P) :
    KVLayer H P S K → (σ → Option S ⊕ Multiset K) → (σ → Option S ⊕ Multiset K) → Prop
  | .recur init _, e, e' => ∀ s, R.src s = none → entryState init (e s) = entryState init (e' s)
  | .attn _ _, e, e' => ∀ s, entryKV (e s) = entryKV (e' s)

namespace RankedShape

variable (R : RankedShape σ P)

theorem recRun_congr (init : S) (step : S → H → S × H) (hS : σ → H) (cross cross' : σ → S)
    (h : ∀ s, R.src s = none → cross s = cross' s) :
    ∀ s, R.recRun init step hS cross s = R.recRun init step hS cross' s := by
  intro s
  obtain ⟨n, hn⟩ : ∃ n, R.rank s = n := ⟨_, rfl⟩
  induction n using Nat.strong_induction_on generalizing s with
  | _ n ih =>
    rw [R.recRun_eq, R.recRun_eq]
    cases hs : R.src s with
    | none => simp [h s hs]
    | some s' => simp only [Option.elim_some]; rw [ih _ (hn ▸ R.src_lt s s' hs) s' rfl]

theorem suffixLayer_congr (L : KVLayer H P S K) (hS : σ → H) (e e' : σ → Option S ⊕ Multiset K)
    (h : L.SameRead R e e') : R.suffixLayer L hS e = R.suffixLayer L hS e' := by
  funext s
  cases L with
  | recur init step =>
    simp only [suffixLayer]
    rw [R.recRun_congr init step hS _ _ h s]
  | attn kv g =>
    simp only [suffixLayer]
    rw [show entryKV (e s) = entryKV (e' s) from h s]

/-- **The run reads only the interface.** Two interface sequences that hand the suffix the same things at every layer
give the same run. -/
theorem suffixRun_congr (ls : List (KVLayer H P S K)) (xS : σ → H) (I I' : ℕ → σ → Option S ⊕ Multiset K)
    (h : ∀ k (hk : k < ls.length), ls[k].SameRead R (I k) (I' k)) :
    ∀ k, R.suffixRun ls xS I k = R.suffixRun ls xS I' k := by
  intro k
  induction k with
  | zero => rfl
  | succ k ih =>
    cases hk : ls[k]? with
    | none => simp [suffixRun, hk, ih]
    | some L =>
      obtain ⟨hlt, hL⟩ := List.getElem?_eq_some_iff.mp hk
      simp only [suffixRun, hk, ih]
      exact R.suffixLayer_congr L _ _ _ (hL ▸ h k hlt)

end RankedShape

/-! ## Factorial cells -/

/-- A decomposition of objects of type `T` (here: interface sequences) into components indexed by `J`: `split` reads
the components, `merge` reassembles them, and reassembling an object's own components gives the object back. -/
structure Components (T J : Type*) (V : J → Type*) where
  split : T → ∀ j, V j
  merge : (∀ j, V j) → T
  merge_split : ∀ t, merge (split t) = t

namespace Components

variable {T J : Type*} {V : J → Type*} (D : Components T J V)

/-- **A factorial cell**: component `j` is taken from `a` if `c j` is true, from `b` otherwise. -/
def cell (c : J → Bool) (a b : T) : T :=
  D.merge fun j => bif c j then D.split a j else D.split b j

/-- A cell that takes from `b` only components on which `a` and `b` agree is `a`. -/
theorem cell_eq_left (c : J → Bool) (a b : T) (h : ∀ j, c j = false → D.split b j = D.split a j) :
    D.cell c a b = a := by
  conv_rhs => rw [← D.merge_split a]
  unfold cell
  congr 1
  funext j
  cases hc : c j
  · simp [h j hc]
  · simp

/-- A cell that takes from `a` only components on which `a` and `b` agree is `b`. -/
theorem cell_eq_right (c : J → Bool) (a b : T) (h : ∀ j, c j = true → D.split a j = D.split b j) :
    D.cell c a b = b := by
  conv_rhs => rw [← D.merge_split b]
  unfold cell
  congr 1
  funext j
  cases hc : c j
  · simp
  · simp [h j hc]

/-- The all-`a` cell is `a`. -/
theorem cell_all_left (a b : T) : D.cell (fun _ => true) a b = a :=
  D.cell_eq_left _ a b (fun _ h => Bool.noConfusion h)

/-- The all-`b` cell is `b`. -/
theorem cell_all_right (a b : T) : D.cell (fun _ => false) a b = b :=
  D.cell_eq_right _ a b (fun _ h => Bool.noConfusion h)

/-- The finest decomposition of interface sequences: one component per (layer, suffix token). Any coarser one (per
layer, per block of layers) or finer one (matrix and convolution buffer separately, when the state is a pair) is also
a `Components`. -/
def byLayerToken {E : Type*} : Components (ℕ → σ → E) (ℕ × σ) (fun _ => E) where
  split I j := I j.1 j.2
  merge F k s := F (k, s)
  merge_split _ := rfl

end Components

section Cells

variable {WA : Wiring ι P} {WB : Wiring κ P} (R : RankedShape σ P) {J : Type*} {V : J → Type*}
  (D : Components (ℕ → σ → Option S ⊕ Multiset K) J V)

/-- **The all-`A` cell is pass `A`.** Running the suffix on the cell that takes every interface component from pass
`A` reproduces pass `A`'s suffix states at every depth. -/
theorem run_cell_all_left (CA : Cut WA R.toShape) (CB : Cut WB R.toShape) (ls : List (KVLayer H P S K))
    (xA : ι → H) (xB : κ → H) (k : ℕ) (s : σ) :
    R.suffixRun ls (xA ∘ CA.emb) (D.cell (fun _ => true) (CA.ifaceSeq ls xA) (CB.ifaceSeq ls xB)) k s =
      forward WA ((ls.map KVLayer.toLayer).take k) xA (CA.emb s) := by
  rw [D.cell_all_left, forward_eq_suffixRun R CA]

/-- **The all-`B` cell is pass `B`**, when the suffix has the same inputs in both passes. -/
theorem run_cell_all_right (CA : Cut WA R.toShape) (CB : Cut WB R.toShape) (ls : List (KVLayer H P S K))
    (xA : ι → H) (xB : κ → H) (hin : ∀ s, xA (CA.emb s) = xB (CB.emb s)) (k : ℕ) (s : σ) :
    R.suffixRun ls (xA ∘ CA.emb) (D.cell (fun _ => false) (CA.ifaceSeq ls xA) (CB.ifaceSeq ls xB)) k s =
      forward WB ((ls.map KVLayer.toLayer).take k) xB (CB.emb s) := by
  have hx : xA ∘ CA.emb = xB ∘ CB.emb := funext hin
  rw [D.cell_all_right, hx, forward_eq_suffixRun R CB]

/-- **Cells equal to pass `A`.** A cell that takes from pass `B` only components on which the two passes agree
reproduces pass `A`. -/
theorem run_cell_eq_left (CA : Cut WA R.toShape) (CB : Cut WB R.toShape) (ls : List (KVLayer H P S K))
    (xA : ι → H) (xB : κ → H) (c : J → Bool)
    (hc : ∀ j, c j = false → D.split (CB.ifaceSeq ls xB) j = D.split (CA.ifaceSeq ls xA) j) (k : ℕ) (s : σ) :
    R.suffixRun ls (xA ∘ CA.emb) (D.cell c (CA.ifaceSeq ls xA) (CB.ifaceSeq ls xB)) k s =
      forward WA ((ls.map KVLayer.toLayer).take k) xA (CA.emb s) := by
  rw [D.cell_eq_left c _ _ hc, forward_eq_suffixRun R CA]

end Cells

/-! ## The question of a two-image input -/

/-- The question block as a ranked shape: rank = index within the question. -/
def questionRShape {z : ℕ} (qpos : Fin (z + 1) → P) : RankedShape (Fin (z + 1)) P :=
  { questionShape qpos with
    rank := Fin.val
    src_lt := by
      intro s s' h
      rcases s with ⟨_ | i, hi⟩
      · exact (Option.some_ne_none s' h.symm).elim
      · simp only [questionShape, qsrc, Option.some.injEq] at h
        subst h
        simp }

/-- The interface sequence handed to the question by tensors: `st k` is the recurrent state entering the question's
first token at recurrent layer `k` (in Qwen3.5: delta-rule matrix and convolution buffer), `kvs k` the multiset of
key-value entries of the context at attention layer `k`. -/
def questionIfaceSeq {z : ℕ} (ls : List (KVLayer H P S K)) (st : ℕ → S) (kvs : ℕ → Multiset K) :
    ℕ → Fin (z + 1) → Option S ⊕ Multiset K :=
  fun k _ =>
    match ls[k]? with
    | some (.recur _ _) => .inl (some (st k))
    | some (.attn _ _) => .inr (kvs k)
    | none => .inl none

/-- **The question run.** The question's hidden states after `k` layers, computed from its own inputs `q`, positions
`qpos`, a recurrent state per recurrent layer and a multiset of context key-value entries per attention layer, taken
from anywhere (one pass, another pass, or a mixture). -/
def questionRun {z : ℕ} (ls : List (KVLayer H P S K)) (qpos : Fin (z + 1) → P) (q : Fin (z + 1) → H) (st : ℕ → S)
    (kvs : ℕ → Multiset K) : ℕ → Fin (z + 1) → H :=
  (questionRShape qpos).suffixRun ls q (questionIfaceSeq ls st kvs)

open Tok in
/-- **The question of a genuine pass is the question run on that pass's tensors.** In a two-image pass with any
interventions `iv` and positions `pos`, suppose `st k` is the recurrent state entering the question's first token at
every recurrent layer `k` and `kvs k` the multiset of the context's key-value entries at every attention layer `k`
(the values of `st` and `kvs` at other layers are irrelevant). Then at every depth the question's hidden states are
`questionRun` of its inputs and these tensors. A mixed factorial cell is `questionRun` applied to tensors from
different passes; the all-`A` cell (all tensors from pass `A`) satisfies these hypotheses for pass `A`, so it
reproduces pass `A`. -/
theorem question_eq_questionRun {p x y z : ℕ} (ls : List (KVLayer H P S K)) (iv : Iv) (pos : Tok p x y z → P)
    (qpos : Fin (z + 1) → P) (hpos : ∀ j, pos (Z j) = qpos j) (inp : Tok p x y z → H) (st : ℕ → S)
    (kvs : ℕ → Multiset K)
    (hst : ∀ k (hk : k < ls.length) init step, ls[k] = .recur init step →
      st k = inState (wiring iv pos) init step (forward (wiring iv pos) ((ls.map KVLayer.toLayer).take k) inp) (Z 0))
    (hkv : ∀ k (hk : k < ls.length) kv g, ls[k] = .attn kv g →
      kvs k = (context iv).val.map
        (fun t => kv (forward (wiring iv pos) ((ls.map KVLayer.toLayer).take k) inp t) (pos t)))
    (k : ℕ) (j : Fin (z + 1)) :
    forward (wiring iv pos) ((ls.map KVLayer.toLayer).take k) inp (Z j) = questionRun ls qpos (inp ∘ Z) st kvs k j := by
  refine (forward_eq_suffixRun (questionRShape qpos) (questionCut iv pos qpos hpos) ls inp k j).trans ?_
  unfold questionRun
  refine congrFun ((questionRShape qpos).suffixRun_congr ls _ _ _ (fun k' hk' => ?_) k) j
  cases hL : ls[k'] with
  | recur init step =>
    intro j' hj'
    obtain rfl : j' = 0 := qsrc_eq_none hj'
    have hget : ls[k']? = some (.recur init step) := by rw [List.getElem?_eq_getElem hk', hL]
    simp only [Cut.ifaceSeq, questionIfaceSeq, hget]
    rw [hst k' hk' init step hL]
    rfl
  | attn kv g =>
    intro j'
    have hget : ls[k']? = some (.attn kv g) := by rw [List.getElem?_eq_getElem hk', hL]
    simp only [Cut.ifaceSeq, questionIfaceSeq, hget, Cut.kvIface, entryKV]
    rw [hkv k' hk' kv g hL, questionCut_out]
    rfl

end Hybrid
