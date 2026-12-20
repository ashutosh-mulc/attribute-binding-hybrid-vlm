# paper_v3: the Qwen3.5 paper (ARR January 2027, deadline 4 Jan 2027 AoE)

Build: `latexmk -pdf main.tex`. Result tables: `python make_tables.py` (command in its docstring), from the E007
test-scene summaries. Do not edit `sections/tab_*.tex` by hand.

Story (DECISIONS.md D16): the memory that leaks also separates. First full draft of all sections: 2026-12-21.

## Open points

- Section "The same state keeps images apart" is exploratory until E009 runs
  (`experiments/E009-separates/`, rules N1-N5). Then remove the TODO and the "exploratory" marks, or revise.
- The method subsection on cache swap and object-cell probe is inside `\iffalse` until E008 runs; drop it otherwise.
- Appendix B numbers are from development scenes. `experiments/design.md` says gate numbers never go in the paper:
  decide whether this appendix is the exception.
- Check venue fields in `refs.bib` against the ACL Anthology; entries without a stated venue are cited as arXiv.
- Not yet done: simulated review, citation check, ARR responsible-research checklist.
