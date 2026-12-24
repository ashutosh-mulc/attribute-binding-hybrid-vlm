# Attribute binding in hybrid vision-language models

Two papers, one folder each. Status as of 24 Dec 2026. The decision log is [DECISIONS.md](DECISIONS.md).

Target: the ACL main track through ARR January 2027, deadline **4 Jan 2027 AoE**.
**28 Dec** is the last day to apply for manual verification as a qualified service contributor
([paper_empirical/SUBMISSION.md](paper_empirical/SUBMISSION.md)).

## The two papers

| Folder | Aim | What the draft says today |
|---|---|---|
| [paper_empirical/](paper_empirical/) | Where the Gated DeltaNet layers of Qwen3.5 lose attribute binding, and a new fix | "Position Is Not Enough". It leads with how the words *first* and *last* depend on the DeltaNet state. The loss of binding is one subsection and one appendix, and the draft has no fix |
| [paper_math/](paper_math/) | Mathematics of the attribute binding problem, with a closed form if there is one | "Which Image Came First?". Lean-checked results about image order, and a criterion for when an edit can repair the harm of an earlier image |

The drafts do not match their aims yet. The gap is written down in DECISIONS D27.

ARR allows no overlap in stated contributions, so each claim has one owner: [paper_math/CLAIMS.md](paper_math/CLAIMS.md).
Older drafts, all about CLIP or merged from the others, are in [archive/](archive/).

## Open before any submission

- [ ] Bring each draft in line with its aim, and decide which paper owns the fix (D27).
- [ ] paper_empirical: remove ColorSwap, file by file in [TODO.md](TODO.md). It is not approved for use (D23).
- [ ] paper_empirical: decide on NaturalBench (only the DOCCI photos cleared the licence review).
- [ ] paper_empirical: cite Rao and Callison-Burch (arXiv 2612.17970), and fill the TODOs.

## Runs not finished

| Run | State |
|---|---|
| E018, order swap on test scenes | registered, not run |
| E020, independent image prefill | gate run 1 failed its validity check, harness fixed, rerun pending |
| E021, NaturalBench jobs | not run (passages and twin tests are done) |
| E022, E023, E024 | registered, not run |
| Math U battery, repair at 2B | registered, not run. Scenes 4600-4799 reserved |

These go to a new GPU machine, not to Kaggle. Setup, the check to run first and the command form are in
[project.yaml](project.yaml). Before a run, `uv run python scripts/gate_ledger.py check <config>` says whether its gates have passed.

## Layout

| Path | What |
|---|---|
| [code/](code/) | Scene renderer (`synth.py`), twin probe (`bprobe.py`) and the Qwen3.5 harness and experiments (`qwen/`) |
| [scripts/](scripts/) | Gate ledger, decision rules per experiment, data preparation, Kaggle launcher |
| [experiments/](experiments/) | E000-E024: one folder each with its registration, configs and results. Gate ledger in `gates.yaml` |
| [results/qwen/](results/qwen/) | Stored result summaries |
| [paper_empirical/](paper_empirical/), [paper_math/](paper_math/) | The two papers. The math folder also holds its Lean project, registered tests and related-work search |
| [notes/](notes/) | Theory direction and the reasoning behind planned experiments. The checklist is in [TODO.md](TODO.md) |
| [archive/](archive/) | Old but useful material, with a note on each item |

Files written before 24 Dec use the old names: `paper_v3` is now `paper_empirical`, `paper_v4_math` is now `paper_math`.

## Setup

```sh
uv sync --locked                # experiments
uv sync --locked --all-groups   # also figures, slides and the archived CLIP analyses
```

Nothing under `data/` and no secrets are committed.
