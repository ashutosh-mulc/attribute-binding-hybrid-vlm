import BindingTheory.Hybrid.Basic

/-!
# State donors: swapping inherited states between images

The state-swap experiments give an image block the recurrent state left by some *other* image `O` that the rest of
the input never attends to. We model `O` as a block of real tokens that only feeds recurrent state: no later token can
attend to it. Each image block's first token takes its state from one of

* `clean`: the state left by the chat prefix (it has read no image);
* `donor`: the state left by the donor image `O`;
* `chain`: the state left by the block just before it (for the second image: the first image; the usual pass).

The second image cannot attend to the first (image mask), the question starts from the prefix state, and the two image
slots have tied positions. These idealisations remove every channel except the inherited states, so the results below
say exactly what the states alone can do:

* `mirror`: "first image clean, second from the donor" on images `(u, v)` computes the same question states as "first
  from the donor, second clean" on `(v, u)`. Exchanging the states is the same as exchanging the images.
* `equal_start_symmetric`: if both images start from the same state (both clean, or both from the donor), the question
  cannot tell the order.
-/

namespace Hybrid

/-- Tokens: chat prefix `P`, donor image `O`, first image `X`, second image `Y` (same length as `X`), question `Z`. -/
inductive Tok5 (p o x z : ℕ) where
  | P (i : Fin (p + 1))
  | O (i : Fin (o + 1))
  | X (i : Fin (x + 1))
  | Y (i : Fin (x + 1))
  | Z (i : Fin (z + 1))
  deriving DecidableEq, Fintype

/-- Where an image block's first token takes its recurrent state from. -/
inductive Start where
  | clean
  | donor
  | chain
  deriving DecidableEq

namespace Tok5

variable {p o x z : ℕ}

def rank : Tok5 p o x z → ℕ
  | P i => i
  | O i => p + 1 + i
  | X i => p + o + 2 + i
  | Y i => p + o + x + 3 + i
  | Z i => p + o + 2 * x + 4 + i

/-- The source of an image block's first token, given the last token of the block before it. -/
def start (st : Start) (prevLast : Tok5 p o x z) : Option (Tok5 p o x z) :=
  match st with
  | .clean => some (P (Fin.last p))
  | .donor => some (O (Fin.last o))
  | .chain => some prevLast

/-- Recurrent sources: image starts per `sx`, `sy`; the question starts from the prefix state. -/
def src (sx sy : Start) : Tok5 p o x z → Option (Tok5 p o x z)
  | P ⟨0, _⟩ => none
  | P ⟨i + 1, h⟩ => some (P ⟨i, by omega⟩)
  | O ⟨0, _⟩ => some (P (Fin.last p))
  | O ⟨i + 1, h⟩ => some (O ⟨i, by omega⟩)
  | X ⟨0, _⟩ => start sx (O (Fin.last o))
  | X ⟨i + 1, h⟩ => some (X ⟨i, by omega⟩)
  | Y ⟨0, _⟩ => start sy (X (Fin.last x))
  | Y ⟨i + 1, h⟩ => some (Y ⟨i, by omega⟩)
  | Z ⟨0, _⟩ => some (P (Fin.last p))
  | Z ⟨i + 1, h⟩ => some (Z ⟨i, by omega⟩)

/-- The donor is invisible to everything after it; the second image cannot see the first. -/
def blocked : Tok5 p o x z → Tok5 p o x z → Bool
  | X _, O _ => true
  | Y _, O _ => true
  | Z _, O _ => true
  | Y _, X _ => true
  | _, _ => false

def vis (t : Tok5 p o x z) : Finset (Tok5 p o x z) :=
  Finset.univ.filter fun s => s.rank ≤ t.rank ∧ blocked t s = false

theorem mem_vis {s t : Tok5 p o x z} : s ∈ vis t ↔ s.rank ≤ t.rank ∧ blocked t s = false := by
  simp only [vis, Finset.mem_filter, Finset.mem_univ, true_and]

theorem src_lt (sx sy : Start) : ∀ t s : Tok5 p o x z, src sx sy t = some s → rank s < rank t := by
  intro t s h
  rcases t with ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ <;>
    cases sx <;> cases sy <;>
    simp [src, start] at h <;> subst h <;> simp [rank] <;> omega

def wiring {Pos : Type*} (sx sy : Start) (pos : Tok5 p o x z → Pos) : Wiring (Tok5 p o x z) Pos where
  pos := pos
  src := src sx sy
  vis := vis
  rank := rank
  src_lt := src_lt sx sy

/-- Exchange the two image slots. -/
def swapXY : Tok5 p o x z → Tok5 p o x z
  | P i => P i
  | O i => O i
  | X i => Y i
  | Y i => X i
  | Z i => Z i

/-- Assemble an input from the prefix, the donor, the two images and the question. -/
def assemble {H : Type*} (pre : Fin (p + 1) → H) (don : Fin (o + 1) → H) (u v : Fin (x + 1) → H)
    (q : Fin (z + 1) → H) : Tok5 p o x z → H
  | P i => pre i
  | O i => don i
  | X i => u i
  | Y i => v i
  | Z i => q i

/-! ### Helper lemmas for the exchange of the two image slots -/

@[simp] theorem swapXY_swapXY (t : Tok5 p o x z) : swapXY (swapXY t) = t := by
  cases t <;> rfl

theorem swapXY_injective : Function.Injective (swapXY : Tok5 p o x z → Tok5 p o x z) :=
  Function.LeftInverse.injective swapXY_swapXY

/-- `swapXY` as an embedding. -/
def swapEmb : Tok5 p o x z ↪ Tok5 p o x z := ⟨swapXY, swapXY_injective⟩

theorem mem_map_swapEmb {F : Finset (Tok5 p o x z)} {s : Tok5 p o x z} :
    s ∈ F.map swapEmb ↔ swapXY s ∈ F := by
  rw [Finset.mem_map]
  constructor
  · rintro ⟨a, ha, rfl⟩
    simpa [swapEmb] using ha
  · intro h
    exact ⟨swapXY s, h, swapXY_swapXY s⟩

/-- Exchanging the slots of the input is exchanging the two images. -/
theorem assemble_swapXY {H : Type*} (pre : Fin (p + 1) → H) (don : Fin (o + 1) → H) (u v : Fin (x + 1) → H)
    (q : Fin (z + 1) → H) (t : Tok5 p o x z) :
    assemble pre don u v q (swapXY t) = assemble pre don v u q t := by
  cases t <;> rfl

/-- Tied positions are invariant under the exchange. -/
theorem pos_swapXY {Pos : Type*} (pos : Tok5 p o x z → Pos) (htie : ∀ i, pos (Y i) = pos (X i)) :
    ∀ t, pos (swapXY t) = pos t
  | P _ => rfl
  | O _ => rfl
  | X i => htie i
  | Y i => (htie i).symm
  | Z _ => rfl

/-- Visibility does not depend on the starts, and the exchange commutes with it. -/
theorem vis_swapXY (t : Tok5 p o x z) : vis (swapXY t) = (vis t).map swapEmb := by
  ext s
  rw [mem_map_swapEmb]
  rcases t with i | i | i | i | i <;> rcases s with j | j | j | j | j <;>
    simp only [swapXY, mem_vis] <;> simp [rank, blocked] <;> omega

/-- Exchanging the slots turns "first from the donor, second clean" into "first clean, second from the donor". -/
theorem src_swapXY_mirror (t : Tok5 p o x z) :
    src .clean .donor (swapXY t) = (src .donor .clean t).map swapXY := by
  rcases t with ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ <;> rfl

/-- With equal clean or donor starts, the exchange commutes with recurrent sources. -/
theorem src_swapXY_equal (st : Start) (hst : st ≠ .chain) (t : Tok5 p o x z) :
    src st st (swapXY t) = (src st st t).map swapXY := by
  cases st with
  | clean => rcases t with ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ <;> rfl
  | donor => rcases t with ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ | ⟨_ | i, hi⟩ <;> rfl
  | chain => exact absurd rfl hst

end Tok5

open Tok5

variable {H Pos S : Type*} {p o x z : ℕ}

/-- **Mirror theorem.** First image clean and second from the donor, on images `(u, v)`, computes the same question
states as first from the donor and second clean, on `(v, u)`. -/
theorem mirror (ls : List (Layer H Pos S)) (pre : Fin (p + 1) → H) (don : Fin (o + 1) → H) (u v : Fin (x + 1) → H)
    (q : Fin (z + 1) → H) (pos : Tok5 p o x z → Pos) (htie : ∀ i, pos (.Y i) = pos (.X i)) (j : Fin (z + 1)) :
    forward (wiring .donor .clean pos) ls (assemble pre don v u q) (.Z j) =
      forward (wiring .clean .donor pos) ls (assemble pre don u v q) (.Z j) :=
  (forward_sim (wiring .clean .donor pos) (wiring .donor .clean pos) swapXY ls (assemble pre don u v q)
    (assemble pre don v u q) (assemble_swapXY pre don u v q) (pos_swapXY pos htie) src_swapXY_mirror
    (fun t => congrArg Finset.val (vis_swapXY t)) (.Z j)).symm

/-- **Equal starts are order-blind.** If both images start from the clean state, or both from the donor state, then
exchanging the images leaves every question state unchanged. -/
theorem equal_start_symmetric (st : Start) (hst : st ≠ .chain) (ls : List (Layer H Pos S)) (pre : Fin (p + 1) → H)
    (don : Fin (o + 1) → H) (u v : Fin (x + 1) → H) (q : Fin (z + 1) → H) (pos : Tok5 p o x z → Pos)
    (htie : ∀ i, pos (.Y i) = pos (.X i)) (j : Fin (z + 1)) :
    forward (wiring st st pos) ls (assemble pre don v u q) (.Z j) =
      forward (wiring st st pos) ls (assemble pre don u v q) (.Z j) :=
  (forward_sim (wiring st st pos) (wiring st st pos) swapXY ls (assemble pre don u v q)
    (assemble pre don v u q) (assemble_swapXY pre don u v q) (pos_swapXY pos htie) (src_swapXY_equal st hst)
    (fun t => congrArg Finset.val (vis_swapXY t)) (.Z j)).symm

end Hybrid
