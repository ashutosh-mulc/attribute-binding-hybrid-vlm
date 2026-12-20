# paper_v3: the Qwen3.5 paper (ARR January 2027, deadline 4 Jan 2027 AoE)

Build: `latexmk -pdf main.tex`. Result tables: `python make_tables.py` (command in its docstring), from the E007
test-scene summaries. Do not edit `sections/tab_*.tex` by hand.

Story (DECISIONS.md D16): the memory that leaks also separates. First full draft of all sections: 2026-12-21.

## Open points

- E009 0.8B confirmed the twin result (N1-N3, N5 pass; N4 n/a). 4B run pending: fill the two TODOs
  (results.tex "Confirmation on fresh scenes", appendix_rules.tex) and the abstract's "for 0.8B".
- Early review (21 Dec) addressed: conv buffer in the rewind, deciding measures, language scope paragraph, release
  statement, limitations (cost, real-world safety). Open: paraphrase robustness (E010).
- The method subsection on cache swap and object-cell probe is inside `\iffalse` until E008 runs; drop it otherwise.
- Appendix B numbers are from development scenes. `experiments/design.md` says gate numbers never go in the paper:
  decide whether this appendix is the exception.
- Check venue fields in `refs.bib` against the ACL Anthology; entries without a stated venue are cited as arXiv.
- Not yet done: simulated review, citation check, ARR responsible-research checklist.
