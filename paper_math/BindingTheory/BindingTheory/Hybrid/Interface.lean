import BindingTheory.Hybrid.Basic
import BindingTheory.Hybrid.Layout

/-!
# The interface theorem: the only routes from earlier tokens to later ones

An intervention study closes or swaps some routes by which earlier tokens (here: two image blocks) reach later tokens
(the question) and attributes the effect to the routes it touched. A reviewer may ask whether a route was missed. This
file answers in the abstract hybrid decoder of `Hybrid.Basic`: cut the token sequence into the later tokens (a
*suffix*, with its own internal wiring) and everything else. Then, layer by layer, the suffix can depend on everything
else **only** through an *interface*:

* at a recurrent layer, the state handed across the cut, i.e. the incoming recurrent state of each suffix token whose
  recurrent source is not a suffix token (in Qwen3.5 this state is the delta-rule matrix together with the short
  convolution buffer);
* at an attention layer, the multiset of (hidden state, position) pairs of the other tokens each suffix token
  attends to; or, if the layer reads attended tokens only through a key-value map `kv` (softmax attention reads them
  only through their keys and values), the multiset of their `kv` images.

Main results:

* `applyLayer_interface`: one layer. If the hidden states entering the layer agree on the suffix and the two passes
  present the same interface, the layer's outputs agree on the suffix.
* `suffix_eq_of_kv_interface_eq`: the whole stack, with attention interfaces given as key-value multisets. If two
  forward passes (with possibly different tokens before the cut, different wirings before the cut, e.g. a usual and a
  rewound pass) give the suffix the same inputs and present it the same interface at every layer, then the suffix's
  hidden states coincide at every depth.
* `suffix_eq_of_interface_eq`: the same with the interface given as (hidden state, position) pairs; no assumption on
  the attention layers is needed.
* `exists_interface_ne_of_suffix_ne`: the contrapositive. If the suffix ends in different states, some layer
  presented it a different interface. There is no third route.
* `question_eq_of_interface_eq`: the instance for the two-image layouts of `Hybrid.Layout`. Under any interventions
  and positions, and any prefix and image lengths, the question's hidden states are determined by its own inputs and
  positions, the recurrent state entering its first token at each recurrent layer, and the key-value entries of the
  prefix and image tokens it can see at each attention layer.

Remark (what the experiment substitutes). The interface is exactly the set of tensors an experiment must transplant to
rebuild the question's computation from another pass: the recurrent states (matrix and convolution buffer) entering
the question's first token, and the key-value entries of the earlier tokens at every attention layer. The theorems
say that transplanting all of them reproduces the donor pass's question states exactly, so a factorial over these
components is exhaustive: any effect on the question is carried by some component of the interface. They do not say
that every component matters (a component may be inert on given stimuli), and they assume the abstract layer types of
`Hybrid.Basic`; they say nothing about floating-point execution.
-/

namespace Hybrid

variable {ι κ σ H P S K : Type*}

/-! ## Incoming recurrent states -/

/-- The recurrent state that token `t` receives at a recurrent layer: the outgoing state of its source, or the layer's
initial state if it has none. -/
def inState (W : Wiring ι P) (init : S) (step : S → H → S × H) (inp : ι → H) (t : ι) : S :=
  (W.src t).elim init (fun s => (recOut W init step inp s).1)

/-- A recurrent layer's (outgoing state, output) at `t` is `step` applied to `t`'s incoming state and input. -/
theorem recOut_eq_inState (W : Wiring ι P) (init : S) (step : S → H → S × H) (inp : ι → H) (t : ι) :
    recOut W init step inp t = step (inState W init step inp t) (inp t) :=
  recOut_eq W init step inp t

/-! ## Suffixes, cuts and interfaces -/

/-- The internal wiring of a block of later tokens (the *suffix*, indexed by `σ`): each suffix token's position, the
suffix token it receives its recurrent state from (`none`: the state comes across the cut, from a token outside the
suffix, or is the layer's initial state), and the suffix tokens it attends to. -/
structure Shape (σ P : Type*) where
  pos : σ → P
  src : σ → Option σ
  vis : σ → Multiset σ

/-- A placement of a suffix of shape `sh` in the pass `W`, i.e. a cut of `W`. `emb` locates the suffix tokens and
`out s` lists the other tokens that suffix token `s` attends to (in practice: the earlier tokens before the cut). The
placement must respect the suffix's positions and internal recurrent sources, and split each visible set into the
suffix part and `out`. Nothing is assumed about where a suffix token with `sh.src s = none` takes its state from:
that state is part of the interface. -/
structure Cut (W : Wiring ι P) (sh : Shape σ P) where
  emb : σ → ι
  out : σ → Multiset ι
  pos_eq : ∀ s, W.pos (emb s) = sh.pos s
  src_eq : ∀ s s', sh.src s = some s' → W.src (emb s) = some (emb s')
  vis_eq : ∀ s, (W.vis (emb s)).val = (sh.vis s).map emb + out s

/-- **The interface of a cut at one layer**, as seen by suffix token `s`, when the layer's input hidden states are
`h`. At a recurrent layer: the incoming recurrent state if `s` receives its state across the cut (`some`), nothing if
its source is a suffix token (`none`). At an attention layer: the multiset of `kv` images of the (hidden state,
position) pairs of the other tokens `s` attends to. -/
def Cut.iface {W : Wiring ι P} {sh : Shape σ P} (C : Cut W sh) (kv : H → P → K) :
    Layer H P S → (ι → H) → σ → Option S ⊕ Multiset K
  | .recur init step, h, s =>
      .inl ((sh.src s).elim (some (inState W init step h (C.emb s))) (fun _ => none))
  | .attn _, h, s => .inr ((C.out s).map fun t => kv (h t) (W.pos t))

/-- An attention layer **reads through** `kv` if its output depends on the multiset of attended (hidden state,
position) pairs only through their images under `kv`. Softmax attention with keys and values computed from (hidden
state, position) reads through `kv = (key, value)`. Recurrent layers satisfy this vacuously. -/
def Layer.ReadsVia (kv : H → P → K) : Layer H P S → Prop
  | .recur _ _ => True
  | .attn f => ∀ h p M M', M.map (fun q => kv q.1 q.2) = M'.map (fun q => kv q.1 q.2) → f h p M = f h p M'

/-- Every layer reads through the identity pairing `(h, p) ↦ (h, p)`. -/
theorem Layer.readsVia_prod_mk (L : Layer H P S) : L.ReadsVia (Prod.mk : H → P → H × P) := by
  cases L with
  | recur _ _ => trivial
  | attn f =>
    intro h p M M' hM
    simp only [Prod.mk.eta, Multiset.map_id'] at hM
    rw [hM]

section Iface

variable {WA : Wiring ι P} {WB : Wiring κ P} {sh : Shape σ P}

/-- Interfaces at a recurrent layer agree exactly when the states handed across the cut agree. -/
theorem Cut.iface_recur_eq_iff (CA : Cut WA sh) (CB : Cut WB sh) (kv : H → P → K) (init : S)
    (step : S → H → S × H) (hA : ι → H) (hB : κ → H) :
    CA.iface kv (.recur init step) hA = CB.iface kv (.recur init step) hB ↔
      ∀ s, sh.src s = none → inState WA init step hA (CA.emb s) = inState WB init step hB (CB.emb s) := by
  constructor
  · intro h s hs
    have := congrFun h s
    simpa [Cut.iface, hs] using this
  · intro h
    funext s
    cases hs : sh.src s with
    | none => simp [Cut.iface, hs, h s hs]
    | some _ => simp [Cut.iface, hs]

/-- Interfaces at an attention layer agree exactly when the multisets of key-value images of the attended tokens
outside the suffix agree. -/
theorem Cut.iface_attn_eq_iff (CA : Cut WA sh) (CB : Cut WB sh) (kv : H → P → K)
    (f : H → P → Multiset (H × P) → H) (hA : ι → H) (hB : κ → H) :
    CA.iface kv (.attn f : Layer H P S) hA = CB.iface kv (.attn f : Layer H P S) hB ↔
      ∀ s, (CA.out s).map (fun t => kv (hA t) (WA.pos t)) = (CB.out s).map (fun t => kv (hB t) (WB.pos t)) := by
  constructor
  · intro h s
    have := congrFun h s
    simpa [Cut.iface] using this
  · intro h
    funext s
    simp [Cut.iface, h s]

end Iface

/-! ## The interface theorem -/

section Main

variable {WA : Wiring ι P} {WB : Wiring κ P} {sh : Shape σ P}

/-- **Interface, one recurrent layer.** If the suffix's inputs agree and the states handed across the cut agree, then
the recurrent layer's (outgoing state, output) agree on the whole suffix. -/
theorem recOut_interface (CA : Cut WA sh) (CB : Cut WB sh) (init : S) (step : S → H → S × H)
    (hA : ι → H) (hB : κ → H) (hagree : ∀ s, hA (CA.emb s) = hB (CB.emb s))
    (hcross : ∀ s, sh.src s = none → inState WA init step hA (CA.emb s) = inState WB init step hB (CB.emb s)) :
    ∀ s, recOut WA init step hA (CA.emb s) = recOut WB init step hB (CB.emb s) := by
  intro s
  -- strong induction on the rank of `s` in pass `B`
  obtain ⟨n, hn⟩ : ∃ n, WB.rank (CB.emb s) = n := ⟨_, rfl⟩
  induction n using Nat.strong_induction_on generalizing s with
  | _ n ih =>
    rw [recOut_eq_inState, recOut_eq_inState WB, hagree s]
    congr 1
    cases hs : sh.src s with
    | none => exact hcross s hs
    | some s' =>
      -- the source is a suffix token of smaller rank
      have hsA := CA.src_eq s s' hs
      have hsB := CB.src_eq s s' hs
      simp only [inState, hsA, hsB, Option.elim_some]
      exact congrArg Prod.fst (ih _ (hn ▸ WB.src_lt _ _ hsB) s' rfl)

/-- **Interface theorem, one layer.** Suppose the hidden states entering a layer agree on the suffix, the layer reads
attended tokens through `kv`, and the two passes present the suffix the same interface at this layer. Then the
layer's outputs agree on the suffix. -/
theorem applyLayer_interface (CA : Cut WA sh) (CB : Cut WB sh) (kv : H → P → K) (L : Layer H P S)
    (hL : L.ReadsVia kv) (hA : ι → H) (hB : κ → H) (hagree : ∀ s, hA (CA.emb s) = hB (CB.emb s))
    (hif : CA.iface kv L hA = CB.iface kv L hB) :
    ∀ s, applyLayer WA L hA (CA.emb s) = applyLayer WB L hB (CB.emb s) := by
  intro s
  cases L with
  | recur init step =>
    simp only [applyLayer]
    rw [recOut_interface CA CB init step hA hB hagree ((CA.iface_recur_eq_iff CB kv init step hA hB).mp hif) s]
  | attn f =>
    have hout := (CA.iface_attn_eq_iff CB kv f hA hB).mp hif s
    -- the suffix part of the attended multiset agrees pair by pair
    have hpair : (fun t => (hA t, WA.pos t)) ∘ CA.emb = (fun t => (hB t, WB.pos t)) ∘ CB.emb := by
      funext s'
      simp only [Function.comp_apply, hagree s', CA.pos_eq, CB.pos_eq]
    -- each attended multiset splits into the suffix part and the part outside the cut
    have hsplitA : (WA.vis (CA.emb s)).val.map (fun t => (hA t, WA.pos t)) =
        (sh.vis s).map ((fun t => (hA t, WA.pos t)) ∘ CA.emb) + (CA.out s).map (fun t => (hA t, WA.pos t)) := by
      rw [CA.vis_eq, Multiset.map_add, Multiset.map_map]
    have hsplitB : (WB.vis (CB.emb s)).val.map (fun t => (hB t, WB.pos t)) =
        (sh.vis s).map ((fun t => (hB t, WB.pos t)) ∘ CB.emb) + (CB.out s).map (fun t => (hB t, WB.pos t)) := by
      rw [CB.vis_eq, Multiset.map_add, Multiset.map_map]
    simp only [applyLayer]
    rw [hagree s, CA.pos_eq, CB.pos_eq]
    apply hL
    rw [hsplitA, hsplitB, hpair, Multiset.map_add, Multiset.map_add]
    congr 1
    simpa [Multiset.map_map, Function.comp_def] using hout

/-- **Interface theorem (key-value form).** Two forward passes `A` and `B` over possibly different tokens and wirings
share a suffix of shape `sh` (cuts `CA`, `CB`). Suppose every attention layer `k` reads attended tokens through
`kv k`, the suffix receives the same inputs in both passes, and at every layer `k` the two passes present the suffix
the same interface (states handed across the cut at recurrent layers, key-value multisets of the attended tokens
outside the suffix at attention layers), computed from the hidden states entering layer `k`. Then the suffix's hidden
states coincide at every depth. -/
theorem suffix_eq_of_kv_interface_eq (CA : Cut WA sh) (CB : Cut WB sh) (ls : List (Layer H P S))
    (kv : ℕ → H → P → K) (hread : ∀ k (hk : k < ls.length), ls[k].ReadsVia (kv k)) (xA : ι → H) (xB : κ → H)
    (hin : ∀ s, xA (CA.emb s) = xB (CB.emb s))
    (hif : ∀ k (hk : k < ls.length),
      CA.iface (kv k) ls[k] (forward WA (ls.take k) xA) = CB.iface (kv k) ls[k] (forward WB (ls.take k) xB)) :
    ∀ k ≤ ls.length, ∀ s, forward WA (ls.take k) xA (CA.emb s) = forward WB (ls.take k) xB (CB.emb s) := by
  intro k hk
  induction k with
  | zero => simpa using hin
  | succ k ih =>
    intro s
    -- depth `k + 1` is layer `k` applied to depth `k`, where the suffix agrees
    have hk' : k < ls.length := hk
    rw [forward_take_succ WA ls xA hk', forward_take_succ WB ls xB hk']
    exact applyLayer_interface CA CB (kv k) ls[k] (hread k hk') _ _ (ih (Nat.le_of_succ_le hk)) (hif k hk') s

/-- **Interface theorem.** Two forward passes share a suffix of shape `sh` (cuts `CA`, `CB`). If the suffix receives
the same inputs in both passes and, at every layer, the two passes present the suffix the same interface (the states
handed across the cut at recurrent layers, the (hidden state, position) pairs of the attended tokens outside the suffix
at attention layers), then the suffix's hidden states coincide at every depth. -/
theorem suffix_eq_of_interface_eq (CA : Cut WA sh) (CB : Cut WB sh) (ls : List (Layer H P S)) (xA : ι → H)
    (xB : κ → H) (hin : ∀ s, xA (CA.emb s) = xB (CB.emb s))
    (hif : ∀ k (hk : k < ls.length),
      CA.iface Prod.mk ls[k] (forward WA (ls.take k) xA) = CB.iface Prod.mk ls[k] (forward WB (ls.take k) xB)) :
    ∀ k ≤ ls.length, ∀ s, forward WA (ls.take k) xA (CA.emb s) = forward WB (ls.take k) xB (CB.emb s) :=
  suffix_eq_of_kv_interface_eq CA CB ls (fun _ => Prod.mk) (fun k _ => ls[k].readsVia_prod_mk) xA xB hin hif

/-- **No third route.** If the suffix receives the same inputs in both passes but ends the stack in different states
at some suffix token, then at some layer the two passes presented the suffix different interfaces. (Apply it to
`ls.take k` for depth `k`.) -/
theorem exists_interface_ne_of_suffix_ne (CA : Cut WA sh) (CB : Cut WB sh) (ls : List (Layer H P S))
    (kv : ℕ → H → P → K) (hread : ∀ k (hk : k < ls.length), ls[k].ReadsVia (kv k)) (xA : ι → H) (xB : κ → H)
    (hin : ∀ s, xA (CA.emb s) = xB (CB.emb s)) (s : σ)
    (hne : forward WA ls xA (CA.emb s) ≠ forward WB ls xB (CB.emb s)) :
    ∃ k, ∃ hk : k < ls.length,
      CA.iface (kv k) ls[k] (forward WA (ls.take k) xA) ≠ CB.iface (kv k) ls[k] (forward WB (ls.take k) xB) := by
  by_contra hcon
  push Not at hcon
  apply hne
  have key := suffix_eq_of_kv_interface_eq CA CB ls kv hread xA xB hin hcon ls.length le_rfl s
  rwa [List.take_length] at key

end Main

/-! ## The question of a two-image input

For the layouts of `Hybrid.Layout` (chat prefix, earlier image, later image, question), cut before the question. The
question's first token receives its recurrent state across the cut (from the later image in the usual pass, from the
prefix under `rewindZ`); every other question token receives it from the question token before it. At attention
layers, the question sees the earlier question tokens and the *context*: the prefix and image tokens it may attend to
(all of them, minus the earlier image under `questionMask`). -/

namespace Tok

variable {p x y z : ℕ}

/-- Question tokens. -/
def isQ : Tok p x y z → Bool
  | Z _ => true
  | _ => false

theorem Z_injective : Function.Injective (Z : Fin (z + 1) → Tok p x y z) := fun _ _ h => by cases h; rfl

/-- `Z` as an embedding. -/
def ZEmb : Fin (z + 1) ↪ Tok p x y z := ⟨Z, Z_injective⟩

/-- The context of the question: the prefix and image tokens the question may attend to under interventions `iv`. -/
def context (iv : Iv) : Finset (Tok p x y z) :=
  Finset.univ.filter fun t => t.isQ = false ∧ blocked iv (Z 0) t = false

end Tok

/-- The internal recurrent sources of the question: the first token takes its state across the cut, every later token
from the one before it. -/
def qsrc {z : ℕ} : Fin (z + 1) → Option (Fin (z + 1))
  | ⟨0, _⟩ => none
  | ⟨i + 1, h⟩ => some ⟨i, by omega⟩

theorem qsrc_eq_none {z : ℕ} {j : Fin (z + 1)} (h : qsrc j = none) : j = 0 := by
  rcases j with ⟨_ | i, hi⟩
  · rfl
  · simp [qsrc] at h

/-- The shape of the question block with positions `qpos`: causal recurrence from its first token and causal attention
within the block. -/
def questionShape {z : ℕ} (qpos : Fin (z + 1) → P) : Shape (Fin (z + 1)) P where
  pos := qpos
  src := qsrc
  vis := fun j => (Finset.Iic j).val

open Tok in
/-- The cut before the question in the two-image pass under interventions `iv` and positions `pos` (the question's
positions are `qpos`). The tokens outside the cut that question token `j` attends to are the prefix and image tokens
it can see. -/
def questionCut {p x y z : ℕ} (iv : Iv) (pos : Tok p x y z → P) (qpos : Fin (z + 1) → P)
    (hpos : ∀ j, pos (Z j) = qpos j) : Cut (wiring iv pos) (questionShape qpos) where
  emb := Z
  out := fun j => ((vis iv (Z j)).filter fun t => ¬ t.isQ = true).val
  pos_eq := hpos
  src_eq := by
    intro j j' h
    rcases j with ⟨_ | i, hi⟩
    · exact (Option.some_ne_none j' h.symm).elim
    · simp only [questionShape, qsrc, Option.some.injEq] at h
      subst h
      rfl
  vis_eq := by
    intro j
    show (vis iv (Z j)).val = _
    conv_lhs => rw [← Multiset.filter_add_not (fun t => t.isQ = true) (vis iv (Z j)).val]
    rw [← Finset.filter_val, ← Finset.filter_val]
    congr 1
    -- the question part of the visible set is the question tokens up to `j`
    have hset : (vis iv (Z j)).filter (fun t : Tok p x y z => t.isQ = true) = (Finset.Iic j).map ZEmb := by
      ext t
      rw [Finset.mem_filter, Finset.mem_map]
      rcases t with i | i | i | i <;> simp [mem_vis, rank, blocked, isQ, ZEmb]
    rw [hset, Finset.map_val]
    rfl

open Tok in
/-- The prefix and image tokens that a question token attends to are the question's context, whichever question token
it is. -/
theorem questionCut_out {p x y z : ℕ} (iv : Iv) (pos : Tok p x y z → P) (qpos : Fin (z + 1) → P)
    (hpos : ∀ j, pos (Z j) = qpos j) (j : Fin (z + 1)) :
    (questionCut iv pos qpos hpos).out j = (context iv).val := by
  simp only [questionCut, context]
  congr 1
  ext t
  rw [Finset.mem_filter, Finset.mem_filter]
  have hj := j.isLt
  rcases t with ⟨i, hi⟩ | ⟨i, hi⟩ | ⟨i, hi⟩ | ⟨i, hi⟩ <;> simp [mem_vis, rank, blocked, isQ] <;> intros <;> omega

open Tok in
/-- **Interface theorem for the question.** Take two passes over two-image inputs, with any interventions and any
prefix and image lengths, in which the question has the same inputs and positions. Suppose every attention layer `k`
reads attended tokens through `kv k`, and at every layer the two passes present the question the same interface:

* at each recurrent layer, the same recurrent state entering the question's first token (in Qwen3.5: the delta-rule
  matrix and the short-convolution buffer);
* at each attention layer, the same multiset of key-value entries of the context (the prefix and image tokens the
  question may attend to).

Then every hidden state of the question is the same in both passes, at every depth. Equivalently, a difference in
what the question computes is carried by one of these tensors at some layer; no other route exists. -/
theorem question_eq_of_interface_eq {p x y p' x' y' z : ℕ} (ls : List (Layer H P S)) (kv : ℕ → H → P → K)
    (hread : ∀ k (hk : k < ls.length), ls[k].ReadsVia (kv k)) (iv iv' : Iv)
    (pos : Tok p x y z → P) (pos' : Tok p' x' y' z → P) (qpos : Fin (z + 1) → P)
    (hpos : ∀ j, pos (Z j) = qpos j) (hpos' : ∀ j, pos' (Z j) = qpos j)
    (inp : Tok p x y z → H) (inp' : Tok p' x' y' z → H) (hin : ∀ j, inp (Z j) = inp' (Z j))
    (hrec : ∀ k (hk : k < ls.length) init step, ls[k] = .recur init step →
      inState (wiring iv pos) init step (forward (wiring iv pos) (ls.take k) inp) (Z 0) =
        inState (wiring iv' pos') init step (forward (wiring iv' pos') (ls.take k) inp') (Z 0))
    (hattn : ∀ k (hk : k < ls.length) f, ls[k] = .attn f →
      (context iv).val.map (fun t => kv k (forward (wiring iv pos) (ls.take k) inp t) (pos t)) =
        (context iv').val.map (fun t => kv k (forward (wiring iv' pos') (ls.take k) inp' t) (pos' t))) :
    ∀ k ≤ ls.length, ∀ j,
      forward (wiring iv pos) (ls.take k) inp (Z j) = forward (wiring iv' pos') (ls.take k) inp' (Z j) := by
  refine suffix_eq_of_kv_interface_eq (questionCut iv pos qpos hpos) (questionCut iv' pos' qpos hpos') ls kv
    hread inp inp' hin (fun k hk => ?_)
  cases hL : ls[k] with
  | recur init step =>
    rw [Cut.iface_recur_eq_iff]
    intro j hj
    obtain rfl : j = 0 := qsrc_eq_none hj
    exact hrec k hk init step hL
  | attn f =>
    rw [Cut.iface_attn_eq_iff]
    intro j
    rw [questionCut_out, questionCut_out]
    exact hattn k hk f hL

end Hybrid
