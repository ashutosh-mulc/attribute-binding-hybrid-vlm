# TODO

## Remove ColorSwap from the drafts before submission

Left in place for now (24 Dec 2026). Line numbers are as of that date.

### paper_v3

- [ ] `sections/abstract.tex` (line 8), `sections/intro.tex` (30), `sections/setup.tex` (44, 65)
- [ ] `sections/results.tex` (11, 20)
- [ ] `sections/appendix_rules.tex` (16, 41)
- [ ] `make_ordinal.py`: drop the two ColorSwap runs (`cs_s`, `cs_l`), then regenerate. This changes `tab_ordinal.tex`,
      `tab_full.tex`, `fig_which.tex` and `numbers.tex`. Do not edit those by hand.
- [ ] Recheck every sentence that quotes a range or count taken from `numbers.tex`
- [ ] `refs.bib`: the ColorSwap entry, once nothing cites it

### paper_merged

- [ ] `sections/abstract.tex` (lines 4, 8), `sections/introduction.tex` (28, 30)
- [ ] `sections/encoders.tex`: the ColorSwap columns of the table (35), its caption (49) and the paragraph (81)
- [ ] `sections/hybrid.tex`: paragraph (101), table row (116) and the sentence at 133
- [ ] `sections/discussion.tex` (12), `sections/limitations.tex` (14)
- [ ] `refs.bib`: the ColorSwap entry, once nothing cites it

### After both

- [ ] Rebuild the PDFs and recheck the page count
