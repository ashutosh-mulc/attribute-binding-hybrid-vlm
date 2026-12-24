# Archive

Old material that is still useful as a source. Nothing here is submitted or kept up to date.

| Folder | Was | What it is | Why it is kept |
|---|---|---|---|
| `draft1_clip_geometry/` | `paper/` | First CLIP draft: binding is in the image and text embeddings, but in different directions | The study of seven encoders and the syntax results |
| `draft2_clip_patches/` | `overleaf_newwriteup/` | Second CLIP draft: selecting patches jointly recovers colour binding | The only record of its numbers. Its raw results are not in this repository |
| `draft3_merged/` | `paper_merged/` | "Present but Unread", the three drafts merged | Its second half is the fullest write-up of binding lost through the DeltaNet state, a source for `paper_empirical/`. `REVIEW_FIXES.md` tracks a review of it |
| `clip_code/` | `code/*.py` | Scripts behind drafts 1 and 2 | Paths are hard-coded to an old machine and need editing |
| `clip_results/` | `results/*.json` | Stored results of those scripts | The numbers in draft 1 |

Drafts 2 and 3 report ColorSwap, which is not approved for use (DECISIONS D23).

## Removed on 24 Dec 2026

These were superseded or could be regenerated. All tracked ones are in commit `d0a1012`
(for example `git show d0a1012:paper_v4_math/main.tex`).

- The math paper's first draft, its backup of 23 Dec and its copy from before the restyle. The current text is `paper_math/paper/`.
- 193 source files that Kaggle runs had sent back unchanged. `paper_math/experiments/kaggle/output/SRC_MANIFEST.txt` lists them.
- PNG previews of draft 1's figures (`figs/`), a job-queue script (`code/runq.sh`) and LaTeX build files.
