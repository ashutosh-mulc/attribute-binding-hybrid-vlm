import BindingTheory.Hybrid.Basic

/-!
# Two images in a hybrid decoder: the interventions of the experiments, stated exactly

Tokens of a two-image input: the chat prefix `P`, the earlier image `X`, the later image `Y` and the question
(caption and answer prompt) `Z`, each block nonempty and processed in this order. The interventions are switches on
the wiring:

* `rewindY` (the paper's **rewind**): the later image's first token receives the recurrent state left by the chat
  prefix, i.e. the state the earlier image started from, instead of the state left by the earlier image. Recurrent
  states include the short-convolution buffer.
* `rewindZ`: the same for the question's first token.
* `imageMask`: later-image tokens cannot attend to earlier-image tokens.
* `questionMask`: question tokens cannot attend to earlier-image tokens.

Positions are an arbitrary function of the token, so **position shift** (positions as if the earlier image were
present, with the earlier image removed) and **position tie** (both images get the same positions) are choices of that
function.

Main results:
* `allClosed_eq_positionShift`: rewind + image mask + question mask computes exactly what the pass without the earlier
  image computes when it is given the shifted positions. (The experiments check this identity numerically.)
* `later_as_first`: rewind + image mask: the later image is computed exactly as a first image (at its positions).
* `later_as_first_recur`: the rewind alone already makes the later image identical to a first image in every recurrent
  layer below the first attention layer.
* `order_symmetry`: with both images starting from the prefix state, the image mask, a rewound question state and tied
  positions, exchanging the two images changes nothing the question computes.
* `order_symmetry_of_slot_free`: more generally, if neither image's representation depends on which slot it is in,
  the question state is rewound and positions are tied, the question cannot tell the order. Contrapositive: an
  order-sensitive answer requires that what came before changes the later image's representation (a leak), or that
  the question's state or the positions carry the order.
-/

namespace Hybrid

/-- Tokens of a two-image input (`Fin (n+1)`: every block is nonempty). -/
inductive Tok (p x y z : ℕ) where
  | P (i : Fin (p + 1))
  | X (i : Fin (x + 1))
  | Y (i : Fin (y + 1))
  | Z (i : Fin (z + 1))
  deriving DecidableEq, Fintype

/-- The interventions of the experiments, as switches (all off: the usual causal pass). -/
structure Iv where
  rewindY : Bool := false
  rewindZ : Bool := false
  imageMask : Bool := false
  questionMask : Bool := false

namespace Tok

variable {p x y z : ℕ}

/-- Order of processing. -/
def rank : Tok p x y z → ℕ
  | P i => i
  | X i => p + 1 + i
  | Y i => p + x + 2 + i
  | Z i => p + x + y + 3 + i

/-- Recurrent sources: the token before, except at the rewound block starts. -/
def src (iv : Iv) : Tok p x y z → Option (Tok p x y z)
  | P ⟨0, _⟩ => none
  | P ⟨i + 1, h⟩ => some (P ⟨i, by omega⟩)
  | X ⟨0, _⟩ => some (P (Fin.last p))
  | X ⟨i + 1, h⟩ => some (X ⟨i, by omega⟩)
  | Y ⟨0, _⟩ => if iv.rewindY then some (P (Fin.last p)) else some (X (Fin.last x))
  | Y ⟨i + 1, h⟩ => some (Y ⟨i, by omega⟩)
  | Z ⟨0, _⟩ => if iv.rewindZ then some (P (Fin.last p)) else some (Y (Fin.last y))
  | Z ⟨i + 1, h⟩ => some (Z ⟨i, by omega⟩)

/-- Attention pairs blocked by the masks. -/
def blocked (iv : Iv) : Tok p x y z → Tok p x y z → Bool
  | Y _, X _ => iv.imageMask
  | Z _, X _ => iv.questionMask
  | _, _ => false

/-- Visible tokens: causal, minus the masked pairs. -/
def vis (iv : Iv) (t : Tok p x y z) : Finset (Tok p x y z) :=
  Finset.univ.filter fun s => s.rank ≤ t.rank ∧ blocked iv t s = false

theorem mem_vis {iv : Iv} {s t : Tok p x y z} : s ∈ vis iv t ↔ s.rank ≤ t.rank ∧ blocked iv t s = false := by
  simp only [vis, Finset.mem_filter, Finset.mem_univ, true_and]

theorem src_lt (iv : Iv) : ∀ t s : Tok p x y z, src iv t = some s → rank s < rank t := by
  intro t s h
  rcases t with ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ <;>
    cases hy : iv.rewindY <;> cases hz : iv.rewindZ <;>
    simp [src, hy, hz] at h <;> subst h <;> simp [rank] <;> omega

/-- The wiring of a two-image pass under interventions `iv` and positions `pos`. -/
def wiring {Pos : Type*} (iv : Iv) (pos : Tok p x y z → Pos) : Wiring (Tok p x y z) Pos where
  pos := pos
  src := src iv
  vis := vis iv
  rank := rank
  src_lt := src_lt iv

/-- Exchange the two image slots (same length). -/
def swapXY {p x z : ℕ} : Tok p x x z → Tok p x x z
  | P i => P i
  | X i => Y i
  | Y i => X i
  | Z i => Z i

@[simp] theorem swapXY_swapXY {p x z : ℕ} (t : Tok p x x z) : swapXY (swapXY t) = t := by
  cases t <;> rfl

/-- Assemble an input from the prefix, the two images and the question. -/
def assemble {H : Type*} (pre : Fin (p + 1) → H) (u : Fin (x + 1) → H) (v : Fin (y + 1) → H)
    (q : Fin (z + 1) → H) : Tok p x y z → H
  | P i => pre i
  | X i => u i
  | Y i => v i
  | Z i => q i

theorem assemble_comp_swapXY {H : Type*} {p x z : ℕ} (pre : Fin (p + 1) → H) (u v : Fin (x + 1) → H)
    (q : Fin (z + 1) → H) : assemble pre u v q ∘ swapXY = assemble pre v u q := by
  funext t; cases t <;> rfl

/-! ### Helper lemmas for the exchange of the two image slots -/

/-- Image tokens (either slot). -/
def IsImage : Tok p x y z → Prop
  | X _ => True
  | Y _ => True
  | _ => False

theorem swapXY_injective {p x z : ℕ} : Function.Injective (swapXY : Tok p x x z → Tok p x x z) :=
  Function.LeftInverse.injective swapXY_swapXY

/-- `swapXY` as an embedding. -/
def swapEmb {p x z : ℕ} : Tok p x x z ↪ Tok p x x z := ⟨swapXY, swapXY_injective⟩

theorem mem_map_swapEmb {p x z : ℕ} {F : Finset (Tok p x x z)} {s : Tok p x x z} :
    s ∈ F.map swapEmb ↔ swapXY s ∈ F := by
  rw [Finset.mem_map]
  constructor
  · rintro ⟨a, ha, rfl⟩
    simpa [swapEmb] using ha
  · intro h
    exact ⟨swapXY s, h, swapXY_swapXY s⟩

/-- Tied positions are invariant under the exchange. -/
theorem pos_swapXY {p x z : ℕ} {Pos : Type*} (pos : Tok p x x z → Pos) (htie : ∀ i, pos (Y i) = pos (X i)) :
    ∀ t, pos (swapXY t) = pos t
  | P _ => rfl
  | X i => htie i
  | Y i => (htie i).symm
  | Z _ => rfl

/-- With both blocks rewound, the exchange commutes with recurrent sources. -/
theorem src_swapXY {p x z : ℕ} (iv : Iv) (hy : iv.rewindY = true) (hz : iv.rewindZ = true)
    (t : Tok p x x z) : src iv (swapXY t) = (src iv t).map swapXY := by
  rcases t with ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ <;> simp only [swapXY] <;>
    simp [src, swapXY, hy, hz]

/-- With the question rewound, the exchange commutes with the recurrent sources of non-image tokens. -/
theorem src_swapXY_of_not_image {p x z : ℕ} (iv : Iv) (hz : iv.rewindZ = true) (t : Tok p x x z)
    (ht : ¬ t.IsImage) : src iv (swapXY t) = (src iv t).map swapXY := by
  rcases t with ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩
  · rfl
  · rfl
  · exact (ht trivial).elim
  · exact (ht trivial).elim
  · exact (ht trivial).elim
  · exact (ht trivial).elim
  · simp only [swapXY]
    simp [src, swapXY, hz]
  · rfl

/-- With the question rewound, non-image tokens receive states only from non-image tokens. -/
theorem src_not_image {iv : Iv} (hz : iv.rewindZ = true) {t s : Tok p x y z} (ht : ¬ t.IsImage)
    (h : src iv t = some s) : ¬ s.IsImage := by
  rcases t with ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩
  · simp [src] at h
  · simp [src] at h; subst h; simp [IsImage]
  · exact (ht trivial).elim
  · exact (ht trivial).elim
  · exact (ht trivial).elim
  · exact (ht trivial).elim
  · simp [src, hz] at h; subst h; simp [IsImage]
  · simp [src] at h; subst h; simp [IsImage]

/-- With the image mask and no question mask, the exchange commutes with visibility. -/
theorem vis_swapXY {p x z : ℕ} (iv : Iv) (hi : iv.imageMask = true) (hq : iv.questionMask = false)
    (t : Tok p x x z) : vis iv (swapXY t) = (vis iv t).map swapEmb := by
  ext s
  rw [mem_map_swapEmb]
  rcases t with i | i | i | i <;> rcases s with j | j | j | j <;>
    simp [vis, rank, blocked, swapXY, hi, hq] <;> omega

/-- Without the question mask, the exchange commutes with the visibility of non-image tokens. -/
theorem vis_swapXY_of_not_image {p x z : ℕ} (iv : Iv) (hq : iv.questionMask = false) (t : Tok p x x z)
    (ht : ¬ t.IsImage) : vis iv (swapXY t) = (vis iv t).map swapEmb := by
  ext s
  rw [mem_map_swapEmb]
  rcases t with i | i | i | i
  · rcases s with j | j | j | j <;> simp [vis, rank, blocked, swapXY] <;> omega
  · exact (ht trivial).elim
  · exact (ht trivial).elim
  · rcases s with j | j | j | j <;> simp [vis, rank, blocked, swapXY, hq] <;> omega

end Tok

/-- Tokens of the input without the earlier image. -/
inductive Tok3 (p y z : ℕ) where
  | P (i : Fin (p + 1))
  | Y (i : Fin (y + 1))
  | Z (i : Fin (z + 1))
  deriving DecidableEq, Fintype

namespace Tok3

variable {p x y z : ℕ}

def rank : Tok3 p y z → ℕ
  | P i => i
  | Y i => p + 1 + i
  | Z i => p + y + 2 + i

/-- The usual causal chain. -/
def src : Tok3 p y z → Option (Tok3 p y z)
  | P ⟨0, _⟩ => none
  | P ⟨i + 1, h⟩ => some (P ⟨i, by omega⟩)
  | Y ⟨0, _⟩ => some (P (Fin.last p))
  | Y ⟨i + 1, h⟩ => some (Y ⟨i, by omega⟩)
  | Z ⟨0, _⟩ => some (Y (Fin.last y))
  | Z ⟨i + 1, h⟩ => some (Z ⟨i, by omega⟩)

def vis (t : Tok3 p y z) : Finset (Tok3 p y z) := Finset.univ.filter fun s => s.rank ≤ t.rank

theorem mem_vis {s t : Tok3 p y z} : s ∈ vis t ↔ s.rank ≤ t.rank := by
  simp only [vis, Finset.mem_filter, Finset.mem_univ, true_and]

theorem src_lt : ∀ t s : Tok3 p y z, src t = some s → rank s < rank t := by
  intro t s h
  rcases t with ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ <;>
    simp [src] at h <;> subst h <;> (simp only [rank, Fin.val_last]; omega)

/-- The usual causal pass without the earlier image, with positions `pos`. -/
def wiring {Pos : Type*} (pos : Tok3 p y z → Pos) : Wiring (Tok3 p y z) Pos where
  pos := pos
  src := src
  vis := vis
  rank := rank
  src_lt := src_lt

/-- The tokens of the input without the earlier image, as tokens of the two-image input. -/
def embed : Tok3 p y z → Tok p x y z
  | P i => .P i
  | Y i => .Y i
  | Z i => .Z i

/-! ### Helper lemmas for the embedding of the input without the earlier image -/

/-- Prefix and later-image tokens. -/
def IsPY : Tok3 p y z → Prop
  | Z _ => False
  | _ => True

theorem embed_injective : Function.Injective (embed : Tok3 p y z → Tok p x y z) := by
  intro a b h
  cases a <;> cases b <;> simp_all [embed]

/-- `embed` as an embedding. -/
def embedEmb : Tok3 p y z ↪ Tok p x y z := ⟨embed, embed_injective⟩

@[simp] theorem P_mem_map_embedEmb {F : Finset (Tok3 p y z)} {i : Fin (p + 1)} :
    (Tok.P i : Tok p x y z) ∈ F.map embedEmb ↔ P i ∈ F :=
  Finset.mem_map' embedEmb (a := P i)

@[simp] theorem Y_mem_map_embedEmb {F : Finset (Tok3 p y z)} {i : Fin (y + 1)} :
    (Tok.Y i : Tok p x y z) ∈ F.map embedEmb ↔ Y i ∈ F :=
  Finset.mem_map' embedEmb (a := Y i)

@[simp] theorem Z_mem_map_embedEmb {F : Finset (Tok3 p y z)} {i : Fin (z + 1)} :
    (Tok.Z i : Tok p x y z) ∈ F.map embedEmb ↔ Z i ∈ F :=
  Finset.mem_map' embedEmb (a := Z i)

@[simp] theorem X_not_mem_map_embedEmb {F : Finset (Tok3 p y z)} {i : Fin (x + 1)} :
    (Tok.X i : Tok p x y z) ∉ F.map embedEmb := by
  simp only [Finset.mem_map, not_exists, not_and]
  intro a _ h
  cases a <;> simp [embedEmb, embed] at h

/-- Prefix and later-image tokens receive states only from prefix and later-image tokens. -/
theorem isPY_of_src {i s : Tok3 p y z} (hi : i.IsPY) (h : src i = some s) : s.IsPY := by
  rcases i with ⟨_ | k, hk⟩ | ⟨_ | k, hk⟩ | ⟨_ | k, hk⟩
  · simp [src] at h
  · simp [src] at h; subst h; trivial
  · simp [src] at h; subst h; trivial
  · simp [src] at h; subst h; trivial
  · exact False.elim hi
  · exact False.elim hi

/-- Prefix and later-image tokens attend only to prefix and later-image tokens. -/
theorem isPY_of_mem_vis {i s : Tok3 p y z} (hi : i.IsPY) (h : s ∈ vis i) : s.IsPY := by
  simp only [vis, Finset.mem_filter, Finset.mem_univ, true_and] at h
  rcases i with k | k | k <;> rcases s with l | l | l <;> simp [IsPY, rank] at hi h ⊢ <;> omega

/-- With the rewind, the embedding preserves recurrent sources (of the question too, if it is not rewound). -/
theorem src_embed (iv : Iv) (hy : iv.rewindY = true) (i : Tok3 p y z) (hi : iv.rewindZ = false ∨ i.IsPY) :
    Tok.src iv (embed i : Tok p x y z) = (src i).map embed := by
  rcases i with ⟨_ | k, hk⟩ | ⟨_ | k, hk⟩ | ⟨_ | k, hk⟩
  · rfl
  · rfl
  · simp only [embed]
    simp [Tok.src, src, embed, hy]
  · rfl
  · have hz : iv.rewindZ = false := by simpa [IsPY] using hi
    simp only [embed]
    simp [Tok.src, src, embed, hz]
  · rfl

/-- With the image mask, the embedding preserves visibility (of the question too, if it is masked). -/
theorem vis_embed (iv : Iv) (hm : iv.imageMask = true) (i : Tok3 p y z)
    (hi : iv.questionMask = true ∨ i.IsPY) :
    Tok.vis iv (embed i : Tok p x y z) = (vis i).map embedEmb := by
  ext s
  rcases i with k | k | k
  · rcases s with l | l | l | l <;>
      simp only [embed, P_mem_map_embedEmb, Y_mem_map_embedEmb, Z_mem_map_embedEmb, X_not_mem_map_embedEmb,
        iff_false, Tok.mem_vis, mem_vis] <;>
      simp [Tok.rank, rank, Tok.blocked] <;> omega
  · rcases s with l | l | l | l <;>
      simp only [embed, P_mem_map_embedEmb, Y_mem_map_embedEmb, Z_mem_map_embedEmb, X_not_mem_map_embedEmb,
        iff_false, Tok.mem_vis, mem_vis] <;>
      simp [Tok.rank, rank, Tok.blocked, hm] <;> omega
  · have hq : iv.questionMask = true := by simpa [IsPY] using hi
    rcases s with l | l | l | l <;>
      simp only [embed, P_mem_map_embedEmb, Y_mem_map_embedEmb, Z_mem_map_embedEmb, X_not_mem_map_embedEmb,
        iff_false, Tok.mem_vis, mem_vis] <;>
      simp [Tok.rank, rank, Tok.blocked, hq] <;> omega

end Tok3

open Tok

variable {H Pos S : Type*} {p x y z : ℕ}

/-- **All three routes closed = positions only.** With the rewind, the image mask and the question mask, every hidden
state of the prefix, the later image and the question equals the one computed without the earlier image, when the
later tokens keep the positions they had with it. -/
theorem allClosed_eq_positionShift (ls : List (Layer H Pos S)) (inp : Tok p x y z → H) (pos : Tok p x y z → Pos)
    (i : Tok3 p y z) :
    forward (wiring { rewindY := true, imageMask := true, questionMask := true } pos) ls inp (Tok3.embed i) =
      forward (Tok3.wiring (pos ∘ Tok3.embed)) ls (inp ∘ Tok3.embed) i :=
  forward_sim (wiring { rewindY := true, imageMask := true, questionMask := true } pos)
    (Tok3.wiring (pos ∘ Tok3.embed)) Tok3.embed ls inp (inp ∘ Tok3.embed) (fun _ => rfl) (fun _ => rfl)
    (fun i => Tok3.src_embed _ rfl i (Or.inl rfl))
    (fun i => congrArg Finset.val (Tok3.vis_embed _ rfl i (Or.inl rfl))) i

/-- **Rewind + image mask: the later image is computed as a first image.** Whatever happens at the question, every
hidden state of the later image equals the one it has when it directly follows the chat prefix (at the same
positions). -/
theorem later_as_first (ls : List (Layer H Pos S)) (inp : Tok p x y z → H) (pos : Tok p x y z → Pos)
    (rz qm : Bool) (j : Fin (y + 1)) :
    forward (wiring { rewindY := true, rewindZ := rz, imageMask := true, questionMask := qm } pos) ls inp (.Y j) =
      forward (Tok3.wiring (pos ∘ Tok3.embed)) ls (inp ∘ Tok3.embed) (.Y j) := by
  have key := forward_sim_gen
    (wiring { rewindY := true, rewindZ := rz, imageMask := true, questionMask := qm } pos)
    (Tok3.wiring (pos ∘ Tok3.embed)) Tok3.embed Tok3.IsPY (fun _ => False) ls inp (inp ∘ Tok3.embed)
    (fun _ _ hi _ h => ⟨Tok3.isPY_of_src hi h, not_false⟩)
    (fun _ _ hi _ h => Tok3.isPY_of_mem_vis hi h)
    (fun _ _ _ => rfl) (fun _ _ => rfl)
    (fun i hi _ => Tok3.src_embed _ rfl i (Or.inr hi))
    (fun i hi _ => congrArg Finset.val (Tok3.vis_embed _ rfl i (Or.inr hi)))
    (fun _ _ h => h.elim) ls.length le_rfl (.Y j) trivial
  rw [List.take_length] at key
  exact key

/-- **The rewind alone, below the first attention layer.** In a stack of recurrent layers (in Qwen3.5: layers 0-2,
before the first attention layer), the rewind makes every hidden state of the later image equal to that of a first
image, whatever the masks and positions. -/
theorem later_as_first_recur (ls : List (Layer H Pos S)) (hrec : ∀ L ∈ ls, L.IsRecur) (inp : Tok p x y z → H)
    (pos : Tok p x y z → Pos) (pos3 : Tok3 p y z → Pos) (rz im qm : Bool) (j : Fin (y + 1)) :
    forward (wiring { rewindY := true, rewindZ := rz, imageMask := im, questionMask := qm } pos) ls inp (.Y j) =
      forward (Tok3.wiring pos3) ls (inp ∘ Tok3.embed) (.Y j) :=
  forward_sim_recur (wiring { rewindY := true, rewindZ := rz, imageMask := im, questionMask := qm } pos)
    (Tok3.wiring pos3) Tok3.embed Tok3.IsPY ls hrec inp (inp ∘ Tok3.embed)
    (fun _ _ hi h => Tok3.isPY_of_src hi h) (fun i hi => Tok3.src_embed _ rfl i (Or.inr hi))
    (fun _ _ => rfl) (.Y j) trivial

/-- **Order symmetry.** Both images start from the prefix state (rewind), the later image cannot see the earlier one,
the question starts from the prefix state, and the two image slots have the same positions. Then exchanging the two
images leaves every hidden state of the question unchanged. -/
theorem order_symmetry {x : ℕ} (ls : List (Layer H Pos S)) (inp : Tok p x x z → H) (pos : Tok p x x z → Pos)
    (htie : ∀ i, pos (.Y i) = pos (.X i)) (j : Fin (z + 1)) :
    forward (wiring { rewindY := true, rewindZ := true, imageMask := true } pos) ls (inp ∘ swapXY) (.Z j) =
      forward (wiring { rewindY := true, rewindZ := true, imageMask := true } pos) ls inp (.Z j) :=
  (forward_sim (wiring { rewindY := true, rewindZ := true, imageMask := true } pos)
    (wiring { rewindY := true, rewindZ := true, imageMask := true } pos) swapXY ls inp (inp ∘ swapXY)
    (fun _ => rfl) (pos_swapXY pos htie) (src_swapXY _ rfl rfl)
    (fun t => congrArg Finset.val (vis_swapXY _ rfl rfl t)) (.Z j)).symm

/-- **Separation requires a channel (slot-free images cannot be told apart).** Suppose the question starts from the
prefix state, is not masked, and the two image slots have the same positions. If each image's representation at every
depth is the same in either slot (`hslot`: nothing that came before changes it), then exchanging the two images leaves
every hidden state of the question unchanged. -/
theorem order_symmetry_of_slot_free {x : ℕ} (ls : List (Layer H Pos S)) (iv : Iv) (hz : iv.rewindZ = true)
    (hq : iv.questionMask = false) (inp : Tok p x x z → H) (pos : Tok p x x z → Pos)
    (htie : ∀ i, pos (.Y i) = pos (.X i))
    (hslot : ∀ k ≤ ls.length, ∀ i : Fin (x + 1),
      forward (wiring iv pos) (ls.take k) inp (.Y i) =
          forward (wiring iv pos) (ls.take k) (inp ∘ swapXY) (.X i) ∧
        forward (wiring iv pos) (ls.take k) inp (.X i) =
          forward (wiring iv pos) (ls.take k) (inp ∘ swapXY) (.Y i))
    (j : Fin (z + 1)) :
    forward (wiring iv pos) ls (inp ∘ swapXY) (.Z j) = forward (wiring iv pos) ls inp (.Z j) := by
  -- image tokens are `fixed`: `hslot` says their states correspond at every depth
  have hfix : ∀ t : Tok p x x z, True → t.IsImage → ∀ k ≤ ls.length,
      forward (wiring iv pos) (ls.take k) inp (swapXY t) =
        forward (wiring iv pos) (ls.take k) (inp ∘ swapXY) t := by
    intro t _ ht k hk
    cases t with
    | P _ => exact False.elim ht
    | X a => exact (hslot k hk a).1
    | Y a => exact (hslot k hk a).2
    | Z _ => exact False.elim ht
  have key := forward_sim_gen (wiring iv pos) (wiring iv pos) swapXY (fun _ => True) IsImage ls inp
    (inp ∘ swapXY) (fun _ _ _ ht h => ⟨trivial, src_not_image hz ht h⟩) (fun _ _ _ _ _ => trivial)
    (fun _ _ _ => rfl) (fun t _ => pos_swapXY pos htie t)
    (fun t _ ht => src_swapXY_of_not_image iv hz t ht)
    (fun t _ ht => congrArg Finset.val (vis_swapXY_of_not_image iv hq t ht)) hfix ls.length le_rfl (.Z j)
    trivial
  rw [List.take_length] at key
  exact key.symm

end Hybrid
