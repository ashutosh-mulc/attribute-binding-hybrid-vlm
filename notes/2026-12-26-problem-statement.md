# Problem statement (26 Dec 2026, working draft)

The full plan, the evidence and the decision rule: [serverchecklist.md](../serverchecklist.md).

With several pictures, a model must bind each attribute to its object, and each such pair to its picture. The second
binding can fail while the first survives: right pair, wrong picture. We ask what tells the pictures apart in a hybrid
model (Qwen3.5: Gated DeltaNet and attention layers), whether that signal is a simple vector, and whether strengthening it
fixes errors in normal use.

| Question | Where | State on 26 Dec |
|---|---|---|
| Does the inherited DeltaNet state tell the pictures apart? | E007, E012, E015, E016 | yes on drawn scenes and real photos, under resets and swaps. E018 (swap, test scenes) pending |
| Is its effect on the later picture one content-independent vector? | E025 | registered |
| Does the model answer from the wrong photo in normal use? | E026 | registered. E016: no capture with two photos (a 5-point drop at 0.8B on DOCCI, post hoc) |
| Does strengthening the signal fix such errors? | not registered | only if E026 shows errors |

Nearest prior work: binding IDs in vision models (Saravanan et al., arXiv 2505.22200), grounding IDs from drawn symbols
(arXiv 2509.24072), binding in hybrid text models (arXiv 2612.23920), position IDs (arXiv 2506.15871), delimiter token
scaling (ICLR 2026, the baseline a fix must beat). "No one has tested a picture tag in a hybrid vision model" rests on a few
searches only and is not to be claimed without a proper search.
