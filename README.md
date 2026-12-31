# How hybrid models keep track of input order

| Folder | What |
|---|---|
| [order-in-state/](order-in-state/) | Experiments. Start with its [README](order-in-state/README.md). [RESULTS_LOG.md](order-in-state/RESULTS_LOG.md) holds the rules for reading results and every result so far |
| [paper/](paper/) | LaTeX of the ACL draft. `main.tex` is the only text file, `refs.bib` the references, `figs/` the figures |

`git diff 8a24e96 -- paper/main.tex` shows what changed since the version sent for internal approval (commit `8a24e96`).

Data, models and raw results are not in git. In a fresh clone run `uv run --frozen ois prepare squad` once in `order-in-state/`.
