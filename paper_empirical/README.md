# paper_empirical: the Qwen3.5 paper (ARR January 2027, deadline 4 Jan 2027 AoE)

Build: `latexmk -pdf main.tex`.

Generated files, never edited by hand:
- `sections/tab_ordinal.tex`, `tab_layers.tex`, `tab_full.tex`, `fig_which.tex`, `numbers.tex`: from the repo root,
  `uv run -q --no-project --with numpy --with pillow -- python paper_empirical/make_ordinal.py` (8 test-run summaries).
- `sections/tab_before.tex`, `tab_rules.tex`: `make_tables.py` (command in its docstring, E007 summaries).
- `sections/tab_carrier*.tex`, `numbers_carrier.tex`: `make_carrier.py` (E021 test summaries).
- `sections/tab_partial*.tex`, `numbers_partial.tex`: `make_partial.py` (T2, R5 and S battery summaries in `paper_math/experiments/results`).

Story: the words "first" and "last" pick an image only through the DeltaNet state the second image inherits.

The aim since 24 Dec is wider: where the Gated DeltaNet layers lose attribute binding, and a fix (DECISIONS D27). The fix is
the fitted partial reset (Section 5.8, Appendix C), moved here from the math paper on 24 Dec (D28). It is shown at 0.8B only and
has limits that the text states. Do not call it a "repair" here: E020 uses that word for something else. The folder was `paper_v3/` until 24 Dec.

## Open points (24 Dec)

- Space: the Conclusion ends on page 8 with about a third of a column free. E018 and E020 need cuts elsewhere.
- **ColorSwap must come out** (not approved for use, DECISIONS D23). It appears in the abstract, introduction, setup,
  results, `tab_ordinal`, `tab_full`, `fig_which` and the rules appendix. The last two tables and the figure are generated,
  so change `make_ordinal.py`, not the files.
- NaturalBench: only the DOCCI photos cleared the licence review (D23).
- Cite Rao and Callison-Burch (arXiv 2612.17970), found by the related-work scan (D22).
- Write "inherited state", not "recurrent state", for images (D24).
- `\todo` markers wait for E020 (gate rerun pending), E018 (not run) and the E021 NaturalBench jobs (not run).
- E022, E023 and E024 are registered and not run.
- Appendix "negative results" uses development scenes. Keep it labelled as such or cut it.
- Before submission: citation check, simulated review, ARR responsible-research checklist, anonymous code release.
