# Working rules for this repository

Two papers for the ACL main track (ARR January 2027, deadline 4 Jan 2027 AoE):

- `paper_empirical/`: where the Gated DeltaNet layers of Qwen3.5 lose attribute binding, and a fix.
- `paper_math/`: mathematics of the attribute binding problem, with Lean proofs.

**Start with [serverchecklist.md](serverchecklist.md)**: the current plan and decision (26 Dec, D29). It is newer than
`TODO.md`, and the 4 January deadline above was dropped on 25 Dec.

Then: [README.md](README.md) (status and setup), [TODO.md](TODO.md) (what to do next, in order),
[DECISIONS.md](DECISIONS.md) (why, newest entries last), [paper_math/CLAIMS.md](paper_math/CLAIMS.md) (which paper owns which claim).

## New machine

```sh
uv sync --locked
uv run python scripts/setup_data.py         # downloads pinned sources, rebuilds the items, checks them
uv run python scripts/gate_ledger.py list   # which gates have passed
```

Then rerun the E007 gate and compare it with the stored summary (`check_new_hardware` in [project.yaml](project.yaml)). No
number from the machine counts before that matches. After that, one command per config:

```sh
uv run python scripts/run_local.py experiments/E022-phrasings/config.gate.yaml results/qwen/E022/gate
```

Results go to `results/qwen/<ID>/<tier>/`. Judge them with `scripts/e0NN_rules.py`, record the gate with `gate_ledger.py set`,
then update the experiment's README and `provenance.yaml`. Commit code before a run and results after it.

## Experiments

- Write the README, configs and gate entry **before** the first run. Never edit the registered sections afterwards. Add
  results and corrections below them.
- Never move a threshold after its run, and never rerun with other scenes or seeds to make a gate pass. A failure is a
  result and is reported.
- The rule script decides a gate, not a reading of the numbers. Only the user may waive one.
- Do not reuse test scenes. Taken: 4000-5499 (E020 to E023 and the U battery), 6000-6949 (planned in `notes/`).
- Scenes 4600-4799 belong to the U battery. Neither paper mentions that run before it has finished.
- Keep each config's dtype, also on newer GPUs. Identity limits: DECISIONS D17.
- Ask the user before adding another model family.

## Data

- ColorSwap is not approved. Do not download, run or report it (D23).
- NaturalBench: only its DOCCI photos cleared the licence review. The Flickr30K half is non-commercial. Whether to keep it is
  the user's decision and is still open.
- Before using a new dataset, check the licence of its images as well as its card, and ask the user.
- Nothing under `data/` and no `.env` goes into git.

## Papers

- Plain, readable prose. No semicolons and no em dashes, also not in citations. Check the PDF text, not only the sources.
- Standard ACL section titles. Body within 8 pages, Limitations after the Conclusion.
- Every number comes from a stored result file, through the `make_*.py` scripts. Do not edit generated tables by hand.
- Every citation is checked against the real paper. Every theorem states the hypotheses of its Lean version.
- For images write "inherited state", not "recurrent state" (D24).
- The two papers may not claim the same contribution (ARR rule). Do not create further paper folders or backup copies.
- When asked for related work, start with what overlaps our claims and what we could benchmark against.

## Judgement

- Before proposing another run or edit, say what it changes about the paper's main claim.
- Say plainly what failed and what is unverified.
- This repository may be public. Keep private details, tokens and names of internal systems out of it.
- Commit and push only when the user asks.
