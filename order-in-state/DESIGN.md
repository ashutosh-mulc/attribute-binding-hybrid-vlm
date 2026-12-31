# What does a recurrent state know about order?

**One-line claim.** From the state it carries, a gated delta-rule memory cannot tell an old, strong memory from a recent, weak one.
Order is an ill-posed inverse problem, and the model solves it with marks that later inputs pick up when they read earlier ones.

The inverse-problem view comes from the snapshot-tomography work on velocity: which properties of a process do snapshots determine?
Here the unknown is order and the observation is the recurrent state. Full proofs are in the paper's Appendix A.

## 1. Mathematics

One head, state S, unit keys. Token t: `S <- a_t S`, then `S <- S + b_t k_t (v_t - S'k_t)'`. Reading a segment X maps S to
`a_X T_X S + Q_X`, with `a_X` the product of its decays, `T_X` the product of `(I - b k k')`, and `Q_X` what X writes into an empty state.

**Theorem 1 (what order leaves behind).** With the updates of A and B held fixed,

    S(A,B) - S(B,A) =  (1 - a_A) Q_B - (1 - a_B) Q_A                      fading
                     + a_A (I - T_A) Q_B - a_B (I - T_B) Q_A              overwriting
                     + a_A a_B (T_B T_A - T_A T_B) S_0                    prompt

*Proof.* S(A,B) = a_B T_B (a_A T_A S_0 + Q_A) + Q_B. Subtract the same with A and B exchanged and write a_B T_B = 1 - (1 - a_B) - a_B (I - T_B). []
If no key of A overlaps a key of B and nothing fades, every term is zero: **the final state is the same in both orders.**

**Theorem 2 (overwriting is leakage).** If B's i-th key reads `leak_i` from what is left of A's memory, then

    |Q_A|^2 - |T_B Q_A|^2 = sum_i b_i (2 - b_i) |leak_i|^2

*Proof.* For a unit key, |(I - b k k')M|^2 = |M|^2 - b(2 - b)|k'M|^2. Sum over B's tokens. []
Memory destroyed equals memory leaked, token by token. So B leaves A intact exactly when nothing of A leaks into B's writes.
The converse for order is false: two identical images leak into each other and still leave no trace of their order.

**Theorem 3 (every state has a past in every order).** Fix keys, decays and write strengths, let the values be free. The set of reachable final
states is the same for every order of the inputs. So no reader of the state alone can name the order without assuming something about the contents.
Special case: without overlap, an older, stronger memory and a newer, weaker one leave the same trace. That is what `gain` tests.

What is *not* covered: the marks. While B is read, its queries read A, and the result changes B's hidden states in later layers and in the
attention cache. The theorems hold per layer with the layer's inputs held fixed; the experiments below run the whole live network.

## 2. Language

| Question | Prediction from the mathematics | Why a linguist should care |
|---|---|---|
| Primacy words (first, earlier, former) against recency words (last, later, latter) | Recency words lean more on fading than primacy words | Same event order, different anchor |
| "second" of three images | Needs marks; old-against-new is not enough | Rank is not recency |
| before / after sentences | Order of mention leaks into order of events, so non-iconic sentences suffer, "B after A" most | The pattern reported for children |
| Hindi, Chinese, Spanish, German, English | The three routes have the same shares in every language | Mechanism, not vocabulary |

## 3. Data

| Data | What is used | Made by | Licence | Default |
|---|---|---|---|---|
| **DOCCI** | 900 test photographs; first sentence of each description | people, both photographs and text | CC BY 4.0 | on |
| **SQuAD 1.1** | 1,313 Wikipedia paragraphs from 441 articles, cut to 96 tokens; questions whose answer is in the cut | people | CC BY-SA 4.0 | on |
| CLEVR | rendered scenes and their true object lists | Blender simulation, no AI model | CC BY 4.0 | opt-in |
| GQA | photographs and scene graphs | people; photographs are from COCO and Flickr | scene graphs CC BY 4.0, photographs unclear | opt-in |
| `drawn` | coloured shapes, letters, template sentences | code from a seed, no image model; the templates and the Hindi, Chinese, Spanish and German prompts were written with an AI assistant | yours | opt-in |

- No AI model wrote, chose or labelled a DOCCI or SQuAD item here. DOCCI's *metadata* file holds Google Cloud Vision output, so it is never read.
- NaturalBench is not used anywhere.
- Question wording: `Does the first image show "{human sentence}"?` and `Does the first passage answer the question "{human question}"?`
- Every question is asked with the inputs in both orders and about both inputs. "Yes" is right exactly half the time, so a yes-bias scores 50 % and adds nothing to the order signal.
- No input appears in two pairs. Eight inputs are held out: their states are the ones that get borrowed.
- All pictures are padded to 448 x 448 and all passages cut to equal length, so positions and states can be exchanged exactly.

## 4. Experiments

**Order signal** is the mean log-odds of the right answer. While input 2 is read, the state splits exactly into what input 2 writes and what it
inherits. Three switches act on the inherited part: marks (off: input 2 reads the state from before input 1, as input 1 itself did, including the
convolution buffer), overwriting, fading. No rank or threshold is chosen.

On real data (`docci`, `squad`, and `clevr`, `gqa` if approved):

| Name | Size per dataset | Tests | Sinks the claim if |
|---|---|---|---|
| `measure` | 64 pairs | Theorems 1 and 2 on real layers | the identities fail numerically |
| `routes` | 200 pairs, 8 order words | All 8 switch settings, an unrelated input's past, swapped positions, cut attention, transplanted state of the reversed order | all routes off still leaves half the order signal, or an unrelated past does not restore it |
| `gain` | 200 pairs | Theorem 3: strengthen input 1's memory without touching order | the carried state alone still gives order, or strength has no effect on it |
| `rank` | 60 triples | "second" cannot be answered from old against new | "second" survives without marks |
| `layers` | 60 pairs | One layer at a time against its measured order signal | no relation |
| `apart` | 100 lists each of 2, 4, 8 | **Improvement:** encode inputs independently, as a cache does, and give each the mark it missed | one borrowed mark does not beat encoding apart |

`apart` in full. A segment acts on the state as `S -> a_X T_X S + Q_X`, so inputs encoded separately can be joined exactly; what is lost is the mark.
Conditions: read together; apart; apart with one mark (every later input is encoded from the state left by one fixed held-out input); apart with
counted marks (input k from the state left by k-1 fixed inputs); each also with written labels ("Image 1:"). The two `last state only` rows repeat
the set-up in the current draft, where the question reads the last block's state instead of the joined one.

On `drawn` data only: `clause` (before / after sentences), `language` (five languages), `repair` (protecting older inputs from overwriting or fading).

The thresholds are in `report.py`. They were written before any large run (the two for `gain` after a pilot with 5 pairs of drawn shapes, those for `apart` before
any `apart` run). Do not move them afterwards; report a failed row as failed.
Qwen3-VL (attention only) runs `routes` and `apart` as the contrast: swapping positions should hurt it more than Qwen3.5.

## 5. What is new, and what is not

- Known: interference vanishes for orthogonal keys (arXiv 2611.32063); additive linear attention ignores order while DeltaNet does not (2609.36337);
  models' sensitivity to event order in before/after sentences (2109.12951); decay gates of hybrid models can be edited after training (2611.40077).
- Read closely before claiming novelty: 2612.17970 (order dependence of Qwen3.5 through its state) and 2612.23920.
- Believed new, after a short search only: the exact three-route split, the age-strength confound with its causal test, and tying iconicity errors to the state.

## 6. Figures


1. `fig1_weave`: the memory drawn as a picture. Same final state in both orders unless strands cross or fade, and strength undoes fading.
2. `fig2_marks`: carried memory alone is ambiguous, marks settle it.
3. `mechanism_<model>_<data>`: overwriting and fading per head, what carries order, age against strength.
4. `apart_<model>_<data>`: accuracy as the list grows, read together, apart, and apart with marks.

Fig. 1 caption: "**Order is invisible to a memory unless inputs overlap or fade.** (a) A gated delta-rule head whose keys are places on a sheet and
whose values are colours, read out everywhere. Cool strands first (top) or warm strands first (middle); bottom, the change between the two.
In the last column the older strands are written 2.4 times stronger and the newer ones 2.4 times weaker, which hides their age. (b) Size of the
order signal, relative to the state, over key overlap and total fading. (c) Mismatch with one remembered state: a whole curve of pasts fits it exactly."

Fig. 2 caption: "**Marks resolve the ambiguity.** 16,000 simulated histories with random strengths and fading. A nearest-neighbour reader gets 73 % of
orders right from the carried strengths (chance 50 %) and essentially all of them from the trace each input leaves in the next."
