# paper_v3: the Qwen3.5 paper (ARR January 2027, deadline 4 Jan 2027 AoE)

Build: `latexmk -pdf main.tex`.

Generated files, never edited by hand:
- `sections/tab_ordinal.tex`, `tab_layers.tex`, `tab_full.tex`, `fig_which.tex`, `numbers.tex`: from the repo root,
  `uv run -q --no-project --with numpy --with pillow -- python paper_v3/make_ordinal.py` (8 test-run summaries).
- `sections/tab_before.tex`, `tab_rules.tex`: `make_tables.py` (command in its docstring, E007 summaries).

Story: the words "first" and "last" pick an image only through the DeltaNet state the second image inherits.

## Open points (23 Dec)

- `\todo` markers wait for E021 (running), E020 and E018 (after the quota reset on 26 Dec).
- If E021's passage runs replicate the dev result, widen title, abstract and introduction from images to inputs.
- Appendix "negative results" uses development scenes. Keep it labelled as such or cut it.
- Before submission: citation check, simulated review, ARR responsible-research checklist, anonymous code release.
