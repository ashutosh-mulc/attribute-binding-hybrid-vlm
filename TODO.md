# TODO

**From 26 Dec: follow [serverchecklist.md](serverchecklist.md). E022 to E024, E030 to E040 and E041 to E046 are paused (D29).**

## Remove ColorSwap from paper_empirical before submission

Left in place for now (24 Dec 2026). Line numbers are as of that date.

- [ ] `sections/abstract.tex` (line 8), `sections/intro.tex` (30), `sections/setup.tex` (44, 65)
- [ ] `sections/results.tex` (11, 20)
- [ ] `sections/appendix_rules.tex` (16, 41)
- [ ] `make_ordinal.py`: drop the two ColorSwap runs (`cs_s`, `cs_l`), then regenerate. This changes `tab_ordinal.tex`,
      `tab_full.tex`, `fig_which.tex` and `numbers.tex`. Do not edit those by hand.
- [ ] Recheck every sentence that quotes a range or count taken from `numbers.tex`
- [ ] `refs.bib`: the ColorSwap entry, once nothing cites it

Afterwards:

- [ ] Rebuild the PDF and recheck the page count

## Experiments

Reasons, setups and proposed thresholds: [notes/2026-12-24-theory-and-experiments.md](notes/2026-12-24-theory-and-experiments.md).
All runs go to the new GPU machine. The steps are in order.

### 1. Check the new GPU first

- [ ] Set up the machine and the data (first two commands in [CLAUDE.md](CLAUDE.md)). All 7 data files must say ok
- [ ] Rerun the E007 gate and compare it with the stored summary (command in [project.yaml](project.yaml))

### Next: where does binding break? (E041 to E046)

Plan: [notes/2026-12-25-binding-stress-plan.md](notes/2026-12-25-binding-stress-plan.md). Not registered yet. After the GPU check:

- [ ] Step 0, re-read the object-count run by shape pair and question form (no GPU)
- [ ] E041, binding or shape recognition? Decides whether E042, E043, E045 and E046 go ahead
- [ ] E044, the ladder from concrete to abstract in text (can run in parallel)
- [ ] E042 shape similarity, E045 make 4B fail, E046 trace the wrong yes, E043 colour similarity

### 2. Finish the registered runs

- [ ] E018, order swap on test scenes
- [ ] E020, gate rerun, then the test
- [ ] E021, NaturalBench jobs (first decide on NaturalBench, DECISIONS D23)
- [ ] E022, E023 and E024, gates then tests
- [ ] Math U battery, repair at 2B (scenes 4600-4799)

### 3. New experiments (planned, not registered)

Before each one: write its README with pass and fail rules, its configs and its entry in `experiments/gates.yaml`.

- [ ] E035, three images: "first / second / third" and the inherited state
- [ ] E036, a second hybrid family (LFM2-VL first): licence and code check, gate, test
- [ ] E037, binding levels in encoders with 2 to 4 objects: extend `code/synth.py`, gate, test
- [ ] E040, binding levels in Qwen3.5 after an earlier image
- [ ] E039, embedding width against swap negatives, small encoders trained from scratch
- [ ] E038, embedding width in released OpenCLIP models (after the E037 gate)
- [ ] E032, probes on unseen colour-shape combinations
- [ ] E030, rebuild the archived shared-patch result. Only if a draft quotes those numbers again

### 4. Theory

- [ ] Cite Lo (arXiv 2608.15971) in both papers and check every claim about dimension against it
- [ ] Search prior work on binding levels (symmetric group) and on fixed-size recurrent states
- [ ] Prove the level and rank bound for every `d`, then the effect of normalisation

### Decisions needed

- [ ] Add a non-hybrid control such as Qwen3-VL? D15 excluded it
- [ ] E036: LFM2-VL (recommended) or InfiniteVL first?
- [ ] Do the binding levels go into the math paper?
