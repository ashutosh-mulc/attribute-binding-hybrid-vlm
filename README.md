# Attribute binding and image order in vision-language models

Status as of 24 Dec 2026. The decision log is [DECISIONS.md](DECISIONS.md).

Target: the ACL main track through ARR January 2027, deadline **4 Jan 2027 AoE**.
**28 Dec** is the last day to apply for manual verification as a qualified service contributor
([paper_v3/SUBMISSION.md](paper_v3/SUBMISSION.md)).

## Drafts

| Folder | Title | State |
|---|---|---|
| [paper_v3/](paper_v3/) | Position Is Not Enough: How Hybrid Vision-Language Models Tell the First Input from the Last | Current empirical draft, Qwen3.5 only. Has open TODOs |
| [paper_merged/](paper_merged/) | Present but Unread: Where Vision-Language Models Lose Attribute Binding | Current empirical draft, contrastive encoders and Qwen3.5 |
| [paper_v4_math/paper/](paper_v4_math/paper/) | Which Image Came First? A Theory of Image Order in Hybrid Vision-Language Models | Theory paper with Lean proofs |
| [paper/](paper/) | Where Contrastive Vision-Language Models Lose Attribute Binding | Earlier draft, source for paper_merged |
| [overleaf_newwriteup/](overleaf_newwriteup/) | Same title | Earlier draft, source for paper_merged |

ARR allows no overlap in stated contributions. Submit **one** of paper_v3 and paper_merged, plus the theory paper if
wanted, split as in [paper_v4_math/CLAIMS.md](paper_v4_math/CLAIMS.md).

## Open before any submission

ColorSwap removal, file by file: [TODO.md](TODO.md).

- [ ] Choose paper_v3 or paper_merged.
- [ ] Remove ColorSwap from the chosen draft. It is not approved for use (DECISIONS D23).
- [ ] Decide on NaturalBench (only the DOCCI photos cleared the licence review) and SugarCrepe (not cleared).
- [ ] paper_v3: cite Rao and Callison-Burch (arXiv 2612.17970), and fill the TODOs.

## Runs not finished

| Run | State |
|---|---|
| E018, order swap on test scenes | registered, not run |
| E020, independent image prefill | gate run 1 failed its validity check, harness fixed, rerun pending |
| E021, NaturalBench jobs | not run (passages and twin tests are done) |
| E022, E023, E024 | registered, not run |
| Theory U battery, repair at 2B | registered, not run. Scenes 4600-4799 reserved |

The first launches on the newer Kaggle account had no internet or GPU (DECISIONS D19).

## Layout

| Path | What |
|---|---|
| [code/](code/) | CLIP analyses (`code/*.py`) and the Qwen3.5 harness and experiments (`code/qwen/`) |
| [scripts/](scripts/) | Kaggle launcher, gate ledger, decision rules per experiment, data preparation |
| [experiments/](experiments/) | E000-E024: one folder each with its registration, configs and results; gate ledger in `gates.yaml` |
| [results/](results/), [figs/](figs/) | Stored result summaries and figures |
| [paper_v4_math/](paper_v4_math/) | Theory paper, Lean project, its registered tests and the related-work search |

## Setup

```sh
uv sync --locked                # experiments
uv sync --locked --all-groups   # also figures, slides and the old CLIP analyses
```

[project.yaml](project.yaml) records the environment of past runs, the model revisions, the data and the check to run on a
new GPU. Nothing under `data/` and no secrets are committed.
