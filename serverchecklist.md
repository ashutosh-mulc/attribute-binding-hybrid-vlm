# Server checklist: read this first

Written 26 Dec 2026 for the agent on the GPU server. The conversation that led to this plan is not available to you. This
file is the record of what was decided and why. Where it differs from `TODO.md`, the notes or an older draft, this file is
the newer one. The rules in [CLAUDE.md](CLAUDE.md) still apply.

## 1. The situation in one page

- **Goal.** A paper with a claim worth publishing on attribute binding in hybrid vision-language models (Qwen3.5: Gated
  DeltaNet layers and attention layers, 3 to 1). The 4 January 2027 deadline in CLAUDE.md and README.md was dropped by the
  user on 25 Dec. Stop by result, not by date.
- **Why the plan changed.** The user said progress was slow because the experiments looked random and led nowhere. From now
  on every run answers one question of the problem statement, and you say which before you propose it.
- **Problem statement.** With several pictures, a model must bind each attribute to its object, and each such pair to its
  picture. The second binding can fail while the first survives: right pair, wrong picture. We ask what tells the pictures
  apart in a hybrid model, whether that signal is a simple vector, and whether strengthening it fixes errors in normal use.
- **What is decided now.** Two registered tests, [E025](experiments/E025-tag-vector/README.md) and
  [E026](experiments/E026-wrong-picture/README.md). E025 asks whether there is a method. E026 asks whether there is a
  problem that needs one. Nothing has been run on Qwen weights.
- **Honest expectation.** E025 passing is about even odds. E026 showing errors at 4B is less than even. The most likely
  outcome is an explanation paper without a fix. That is an acceptable result. Do not add experiments to avoid it.

## 2. How to work with this user

- Short, plain answers. Explain at length only when they write "explain". No analogies, little jargon.
- With any number, say which model size and which picture (the first or the last) it is about.
- Say plainly what failed and what is unverified.
- Before proposing a run or an edit, say what it changes about the main claim.
- **The user wants a problem that shows up without us editing the model.** Resets, swaps and reading pictures separately can
  explain a gap. They are not the gap. The user rejected "read each picture separately" as a headline test: without labels
  it fails by construction, and reviewers would call that circular.
- Ask before adding a model family or a dataset. Only the user can waive a gate.
- CLAUDE.md says to commit code before a run and results after it, and also to commit and push only when asked. Ask once at
  the start whether you may commit and push run results. The repository is public, so every push is published.

## 3. What we know

"Look-alike" below means two drawn pictures with the same two shapes and exchanged colours.

### 3.1 The explanation side is well supported
| Finding | Numbers | Source and limit |
|---|---|---|
| Resetting the inherited state at the second picture stops the model answering about the **first** | 4B yes/no correct 97.9% to 45.8%. It says yes to the other picture's caption 0.3% to 98.0% of the time. Pairing 1.00 to 0.23 (4B), 0.99 to 0.44 (0.8B) | E012, 300 test scenes |
| The state left by an **unrelated** picture restores it, so the state's content about that picture is not needed | 4B correct 95.5% | E012 |
| Exchanging which picture inherits the state moves the answer to the other picture | all 50 scenes, with and without "Picture 1:" labels | E015, **0.8B dev only**. Its test run E018 is registered and not run |
| The second picture's attention keys and values carry most of the effect | 1.13, 1.20, 0.83 of the first-picture contrast at 0.8B, 2B, 4B. The DeltaNet state alone gives about 0 | paper_math S battery, `paper_math/experiments/README.md`. **This claim belongs to paper_math** (`paper_math/CLAIMS.md`) |
| The words "first" and "last" stop selecting a picture after the reset | removed at 4B | E019 |
| "Picture 1:" labels do not undo the reset cost | | E010, 0.8B dev |
| The same holds on real photos | DOCCI photos only, first-photo pairing: 0.95 to 0.18 (0.8B), 0.99 to 0.09 (4B). Another photo's state keeps it (0.95, 0.99) | E016, 263 DOCCI items. **Post hoc filter.** The registered E016 numbers include Flickr30K items, which are not cleared |

### 3.2 The problem side is weak
| Finding (no edit of the model) | Numbers |
|---|---|
| 4B, question about the **last** picture after a look-alike | 90.3, 90.2, 90.3, 89.8% correct in four runs (E007, E009, E012, E021), against about 100% with one picture. The errors are mostly **rejecting the right caption** (about 15%), only about 4 to 5% accepting the other picture's. So do not call this a wrong-picture error |
| 0.8B, question about the **last** picture after a look-alike | 24.5% correct against 83.7% with one picture (E007). It says yes to the first picture's caption 82% of the time. E019 shows 0.8B does not follow "first"/"last" on these scenes at all, so a stronger signal may not help there |
| Real photos, two at a time, last-photo pairing | 0.8B 0.94 alone, 0.89 with another photo first. 4B 1.00 alone, 0.99 with another first (DOCCI, post hoc). E016's registered verdict was "no capture", whose threshold is a 15-point drop |

## 4. The papers the user sent, and what they are worth to us

The user asked whether any of these supports our case. **None of them proves it.** Figures marked "read" were read from the
paper. Check them again before citing.

| Paper | What it shows | Use to us |
|---|---|---|
| Saravanan et al., *Investigating Mechanisms for In-Context Vision Language Binding*, arXiv 2505.22200 | LLaVA-OneVision-7B, one image at a time. Adding the mean difference vector swaps which object goes with which item (accuracy 1.00 to 0.00 and 0.05), random vectors do nothing (read). I found no sample size | **Keep as method.** E025 is its picture-level version. Not evidence for our claim |
| *Uncovering Grounding IDs*, arXiv 2509.24072 | Drawn symbols create hidden tags. Swapping activations follows the symbol 0.98 (Qwen2.5-VL-7B), 0.75/0.82 (InternVL3.5-8B), 0.93/0.73 (Qwen2.5-VL-3B). Symbols with lines raise 20-object description accuracy 0.12 to 0.40 (read) | **Keep as method and possible baseline.** Partial support: attention models, within one image, needs drawn symbols |
| Sarkar, *CultureHaystack*, WACV 2027 workshops | 884 targets, 1 to 5 photos, seven models | **Drop as evidence for our case.** Keep the citation and borrow the design (a photo shown against not shown) |
| Lee et al., delimiter token scaling, ICLR 2026, arXiv 2602.01984 | Scaling picture delimiter states helps multi-image benchmarks (MuirBench, Qwen2.5-VL-3B 37.31 to 42.42, read) | **The baseline any fix must beat.** Hooks already exist in `code/qwen/g5.py` |

About CultureHaystack:
- The CVF PDFs refuse downloads. I read the authors' code (github.com/sprnjt/wacv-lvr, branch `camera-ready-884`, the
  `paper.md` on main is an older study) and results (Hugging Face `shinjinii/culturehaystack-results`). The final paper text
  is unseen.
- Their accuracy falls with more photos for LFM2.5-VL-3B, Granite-vision-4.1 and Gemma-3-4B. My own post hoc analysis of
  their released answers asked whether showing a photo raises the chance its option is picked (targets known alone, points,
  item / country): LFM2.5 3.4 / 10.4, Granite 2.6 / 3.9, and about 0 for the other five, **Gemma-3-4B included**. So only two
  models make wrong-photo errors, and Granite is attention-only. This does not show that hybrids are worse.
- LFM2.5 has only short convolutions, no long-running state.
- Their photos have mixed Wikimedia licences and are not approved. Do not download or use them.

To check before any novelty claim (seen in a quick read or search, not studied): binding in hybrid text models (arXiv
2612.23920), position IDs as the carrier of order (arXiv 2506.15871), cross-image heads (arXiv 2611.21539, 2508.13744), two
memories in Qwen3.5 on one image (arXiv 2612.08134). "Nobody has tested a picture tag in a hybrid vision model" rests on a
few searches. Do not write it without a proper search.

## 5. The decision

E025 reading (does one added vector restore the reset model) and E026 primary (Qwen3.5-4B, labelled format, 5 photos,
capture >= 0.03 with CI lower > 0) decide together:

| | E025: T1 and T2 pass at both sizes | E025: they do not |
|---|---|---|
| **E026 shown** | Build the fix. Register it first (section 6) | There is a problem and no vector. Report both. Do not improvise a fix. Ask the user |
| **E026 not shown** | Explanation paper with the vector. No fix for Qwen3.5 in this setting | Explanation paper from E007 to E019 and E018. Tell the user that the method route is closed |

Partial outcomes, fixed in the registrations:
- E025 passes at one size only: report that size only.
- Only `tag_pos` restores (the per-position change): a content-independent change, not one vector.
- Random control also restores: not interpretable.
- E026 shown only without labels, or only at 0.8B or 2B: report exactly that. The user decides.
- "Specific to the hybrid" needs the paired difference against Qwen3-VL-4B with CI lower > 0, and even then is not proof.

## 6. If a fix is justified

Nothing here is registered yet. Write a new registration before any run.
- The edit: normal reading plus a multiple of the tag on the later pictures. Choose the multiple on tuning items only.
- **The tag was estimated for "second picture against first", with two pictures.** With five, picture k may need its own
  vector. Measure that before assuming one tag for all later pictures.
- The tag is estimated on drawn 256-px pictures. It may not carry over to photos. Re-estimate it on tuning photos.
- **Never select the items the model got wrong** and test the fix on them: almost any change flips some of them back. Run on
  all items and report capture, accuracy with the control photo and accuracy alone.
- E026's test items will have been seen. Tune on other DOCCI groups (the gate groups, and the yes/no DOCCI groups E026 does
  not use, all of which were scored before in two-photo conditions). Say so.
- Compare against delimiter scaling, a prompt that asks the model to name the picture first, and labels.
- An earlier fix (the fitted partial reset, D28) passed at 0.8B only and lost yes/no accuracy overall. A new one must not.
- To tie errors to the state and not only to the model family, show that a reset raises capture and the tag lowers it.

## 7. Why the tests are built this way

- **E025 measures above chance.** After a reset pairing is already 0.44 at 0.8B. Merely wrecking the second picture's memory
  moves it to 0.5, which would look like "half recovered". `q` = (pairing - 0.5) / (normal pairing - 0.5) avoids that, and a
  random vector of the same size is the control.
- **Keys are rotated by position** in the cache, so they are un-rotated before averaging. `I25_unrot` checks this against
  the model's own keys. If it fails, the averaged vector means nothing.
- **E026 uses a control photo in the partner's place.** More photos can lower accuracy without any wrong-photo error
  (Gemma-3-4B above). Only the difference between partner and control shows the wrong photo being used.
- Only pairs answered correctly alone count. Photos repeat across groups, so the bootstrap is over groups that share photos.
- The labelled format is primary so that nobody can say the model was not told which picture is which. The unlabelled one
  also tests whether the model can find "the third image" at all, so a difference between the two matters.
- 4B and 5 photos are primary, fixed in advance, so that one of many cells cannot be picked afterwards.
- Only DOCCI photos (the cleared part of NaturalBench). Qwen3-VL is the one attention-only control the user approved
  (25 Dec). InternVL and other families are not approved.

## 8. Run checklist

- [ ] 1. `git pull`, `uv sync --locked`, `nvidia-smi` (driver at least 580.65.06, see `project.yaml`).
- [ ] 2. The harness loads each model's `main` branch. Compare it with the pinned revision in `project.yaml`, for every model:
  `uv run python -c "from huggingface_hub import HfApi; print(HfApi().model_info('Qwen/Qwen3.5-4B').sha)"`.
  If one differs, stop and tell the user.
- [ ] 3. **New-hardware check. Nothing from this machine counts before it matches.**
  `uv run python code/qwen/e007_gate.py --out build/e007_check`, then compare `build/e007_check/e007_gate_summary.json` with
  `results/qwen/E007/gates/out/e007_gate_summary.json`: every `gate/G7_*`, `G8_*` and `G9_*` flag must be true.
- [ ] 4. `uv run python scripts/setup_data.py`. It must end with "all data matches the manifest".
- [ ] 5. `uv run python scripts/gate_ledger.py list`.
- [ ] 6. E025 gate, then judge and record it (commands in its README, section "Run").
- [ ] 7. E026 gates G26 (Qwen3.5-0.8B) and G27 (Qwen3-VL-2B), then judge and record them.
- [ ] 8. Test runs for the gates that passed. First E025 (0.8B, 4B), E026 `main.4b` and `main.vl4b`. Then the other E026 sizes.
  Each E026 test run has 42,840 trials. The run prints seconds per trial. The 0.8B gate is faster than 4B will be.
- [ ] 9. E018, registered earlier and kept, gates clear:
  `uv run python scripts/run_local.py experiments/E018-order-swap-test/config.main.08b.yaml results/qwen/E018/main_08b`
  (and `4b`), then `uv run python scripts/e018_rules.py results/qwen/E018/rules_08b.json results/qwen/E018/main_08b/out/g15_summary.json results/qwen/E012/main_08b/out/g12_summary.json`.
- [ ] 10. Add results under "Results" in each README, fill `provenance.yaml`, update the README status table and, for new
  claims, `paper_math/CLAIMS.md` (E025 and E026 belong to paper_empirical, the attention-memory location stays paper_math's).
- [ ] 11. Apply section 5. **Report to the user and stop** before registering anything new.

## 9. When something goes wrong

- **An identity fails:** the harness is wrong. Fix it, commit, rerun into a new folder, record both runs.
- **A gate fails on behaviour** (not readable, reset does not cost, alone accuracy low): that is a result. Report it.
- Never move a threshold after its run. Never rerun with other scenes or seeds to make a gate pass.
- Out of memory: do not change the dtype a config names. Tell the user.
- `run_local.py` refuses uncommitted code and a folder that already holds a run.
- `e026_rules.py` stops with an assertion if a run is incomplete. Rerun into a new folder.
- A Qwen3-VL **Thinking** checkpoint opens its answer with reasoning, so the first token is no answer. `g26.py` refuses it.
  Use the `-Instruct` revisions in the configs.
- numpy `True + True` is `True`. Cast to int before counting double errors.

## 10. Do not

- Run E022 to E024, E030 to E040 or E041 to E046. They are paused (D29) although `TODO.md` still lists them.
- Use ColorSwap, any Flickr30K item, or any new dataset without asking.
- Reuse test scenes: 4000-5499 are taken, 5500-5799 are E025's, 6000-6949 are reserved in `notes/`.
- Mention the U battery (scenes 4600-4799) in a paper before it has run.
- Commit anything under `data/` or any `.env`.

## 11. What has and has not been tested in the new code

- `g25.py`, `g26.py` and both rule scripts were run on a laptop CPU with tiny random-weight Qwen3.5 and Qwen3-VL models.
  E025's identities held in float32 and float16 (`I25_unrot` 5e-7 and 2e-3). The rule scripts gave the intended readings on
  made-up data. E026's trial plan was checked on all 615 groups: no photo twice in a prompt, and lure and control trials
  differ in one slot only.
- **Not tested:** real weights, a GPU, memory use, speed, and the Qwen3-VL Instruct weights (only their config and chat
  template were read: same picture resizing as Qwen3.5, prompt ends at the answer). No number from the toy runs means
  anything.

## 12. Open items outside this decision

- paper_empirical still leads with the order words. Reframe it only after E025 and E026 are read.
- ColorSwap has to come out of paper_empirical (D23, `TODO.md`). The NaturalBench Flickr30K half is the user's decision.
- The math paper's U battery (repair at 2B) is registered and not run.
