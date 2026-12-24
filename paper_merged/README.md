# paper_merged: Present but Unread

"Where Vision-Language Models Lose Attribute Binding". The merge of `paper/`, `overleaf_newwriteup/` and `paper_v3/`
(DECISIONS D20). Status as of 24 Dec 2026.

Build: `latexmk -pdf main.tex`.

- Part A: contrastive encoders (binding is encoded but misaligned, and a joint patch rule recovers colour).
- Part B: Qwen3.5 (the state the second image inherits, its harm and its use for telling images apart).

## Open points

- **ColorSwap must come out** (not approved for use, DECISIONS D23). It appears in the abstract, introduction, encoders
  table and text, hybrid section, discussion and limitations.
- SugarCrepe did not clear the licence review, and only the DOCCI half of NaturalBench did.
- The joint-selection and CLIP ColorSwap numbers come from the earlier v2 draft. Their raw results are not in this
  repository.
- Review 1 text fixes are done. The items that need new runs are listed in [REVIEW_FIXES.md](REVIEW_FIXES.md).
- Do not submit together with `paper_v3/`: they report the same results.
