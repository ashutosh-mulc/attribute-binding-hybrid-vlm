# order-in-state

Does a hybrid model's recurrent state know which input came first, and how? Read `DESIGN.md` for the theory and the plan.


## Frozen on 1 January 2027

New experiments go into new files (`control.py`, see [CONTROL.md](CONTROL.md)), so that the numbers already in the paper cannot change.

- **Which results can be used together?** Run `cat src/order_in_state/{gdn,model,real,combos}.py | md5sum` in the folder that made them. `d132f8d3243e48b4b1a4e1e7ef8f0be1` is the code of every version since the 16 combinations were added.
- **Numbers are read with one digest only**, the one in this folder, also for results made by an older copy. It needs no GPU:
  `.venv/bin/ois digest --results /old/folder/results /old/folder/results_combos results results_combos`
- **A fresh clone has no `data/`.** Copy it from the newest older folder. `md5sum data/squad/items.jsonl` must give `9d6fc40e8cce88476c3c43e15193a200`.
- **Before a number enters the paper:** `python paper/check_numbers.py` ties each number to the digest line with the same model, data and question.

## New runs for the ACL version (start here)

Unzip over the folder you already have on the H100 and keep its `results/`, `data/docci/images` and `.venv`, so nothing is made twice.

```bash
bash run_h100.sh smoke      # first: 2 pairs, 4B. 'all' must be -100 and 'err' below 0.05
bash run_h100.sh            # everything; the same command continues after a crash
bash run_h100.sh digest     # print the numbers again, no GPU
```

The H100 runs only what does not fit a Kaggle T4 in float32. Qwen3.5 0.8B and 2B and Granite 1B run on Kaggle, with the same code and questions, and are not repeated here. Everything goes to `results_combos/`.

| Step | What | Models |
|---|---|---|
| 1 | All 16 combinations of the four routes, 200 pairs, DOCCI and both SQuAD questions | Qwen3.5 4B and 9B, Qwen3-VL 4B (4 combinations) |
| 2 | The same on text (8 combinations, no positions in this model) | OLMo-Hybrid 7B |
| 3 | Only what step 1 does not cover: marks removed, another past, attention cut; 2, 4, 8 inputs read apart | Qwen3.5 4B and 9B, Qwen3-VL 4B |

**Added 1 January 2027: where is the mark?** The second input is read with or without the mark, and its stored attention entries and the state for the question are taken from either run (`locate.py`, five passes per question).

```sh
.venv/bin/ois run --model Qwen/Qwen3.5-4B --only locate --data docci mention --dtype float32 --batch-size 8 --out results_combos
.venv/bin/ois run --model allenai/Olmo-Hybrid-Instruct-DPO-7B --only locate --data mention squad --dtype float32 --out results_combos
.venv/bin/ois digest --results results results_combos      # sections E and F are new, E needs no new run
```

`mention` is a new question on the same SQuAD paragraphs: *Does the first passage mention "..."?* The phrase is a SQuAD answer with a name or a number, picked by rule. No new data and no AI-made text.

**Nothing is downloaded.** The script first lists which models and photographs it finds, and stops before using the GPU if one is missing.

- **Models** come from this machine's Hugging Face cache: `HF_HOME` if you have set it, else `~/.cache/huggingface`. Elsewhere? `HF_HOME=/path/to/huggingface bash run_h100.sh`. Local folders work too: `VISION="/models/Qwen3.5-4B" bash run_h100.sh`.
- **DOCCI** photographs come from `data/docci/images` if they are there, else from the `google/docci` entry in the cache, else from `DOCCI_DIR=/folder/with/test_*.jpg`. Small 448 px copies (50 MB) are kept in `data/docci/images`, so that every machine sees the same pixels.
- **SQuAD** needs nothing: the paragraphs used are in this package (2 MB). Git leaves `data/` out. In a fresh clone copy `data/` from an earlier folder, or run `uv run --frozen ois prepare squad` once.
- To allow downloads of what is missing: `DOWNLOAD=1 bash run_h100.sh`.

**Plain DeltaNet kernel.** The runs use transformers' own PyTorch version, so the "falling back to its reference PyTorch implementation" warning is expected. `flash-linear-attention` was only 10 to 17 % faster for a whole model on a T4 and rounds to about three digits on A6000 and H100, which blurs the check that all four exchanges give the reversed prompt. If it is installed, remove it: `uv pip uninstall flash-linear-attention fla-core`.

**Photograph size.** `OIS_PX=224` (49 tokens) or `OIS_PX=672` (441 tokens) shows the same photographs with fewer or more tokens. Use a separate `--out` folder for each.

**Out of memory:** `BATCH=8 bash run_h100.sh`, or `VISION="Qwen/Qwen3.5-9B" BATCH=4 bash run_h100.sh` for the largest model only. `TEXT=""` skips OLMo.

### Sending the results back

Only `digest.txt` is needed: one screen of plain text. Copy it, photograph it or type it. Each line ends in three letters computed from the line, and `ois check digest.txt` finds mistyped lines. How to read a line of part A:

    A1 Q4B docci | n200 follows 100 right 95 logit 3.1 | S 78+-2 A 15+-1 P 0+-1 Q 5+-1 | all -100+-1 S-only -57+-3 bend 4 err 0.002 | DTC

`follows` = share of pairs on which both *first* and *last* move the answer the right way, with a preference for yes or no cancelled (the paper's measure). `right` = plain accuracy. `S A P Q` = per cent of the full reversal due to marks (states), attention, positions and the question's state, with half the 95 % interval. `all` = signal left when all four are exchanged. `bend` = largest departure from simple addition. `err` = largest difference, in logits, between "all four exchanged" and the real prompt with the inputs in the other order.

## The first runs (`run.sh`)

```bash
bash run.sh                                   # everything: environment, GPU check, models, experiments, report
PRESET=smoke MODELS=Qwen/Qwen3.5-0.8B bash run.sh     # do this first: a quick end-to-end check
```

- **Environment:** `uv.lock` pins every package. PyTorch ships with CUDA 12.6, so the NVIDIA driver must be 525 or newer. No system CUDA needed.
- **Data:** the SQuAD paragraphs are in `data/`. The 900 DOCCI photographs come separately, because of their size. Either unzip `docci-photos-1.zip` and `docci-photos-2.zip` in the folder that holds `order-in-state/`, or do nothing: `run.sh` fetches them from the official archive (reads up to 7 GB, keeps 50 MB).
- **Models:** downloaded to `./models`. Already have them? `MODELS="/path/to/Qwen3.5-4B" bash run.sh`
- **Results:** `results/report.md`, `results/figures/`, raw answers in `results/<model>/<preset>/<data>/*.jsonl`.
- **Killed job:** run the same command again. Finished items are skipped.

## No internet on the H100

On any Linux x86_64 machine with internet run `bash pack_offline.sh`, copy the folder over, then `bash run_h100.sh`. It finds `offline/` by itself.

## Useful switches

| | |
|---|---|
| `BATCH=16 bash run.sh` | if the GPU runs out of memory (default 32) |
| `uv run ois run --model M --only routes gain` | some experiments only |
| `DATA="docci squad clevr" bash run.sh` | more datasets; first `uv run ois prepare clevr` (or `gqa`) on a machine with internet |
| `DATA="docci squad drawn" bash run.sh` | adds the code-drawn simulations |
| `uv run ois prepare docci squad` | rebuild `data/` from the official files (docci streams 7 GB) |
| `uv run ois figures` | redraw the motivation figures |
| `uv run ois report --preset smoke` | rebuild the report |

Do not mix `--pairs`, `--words` or `--image-size` values in one results folder; use `--out` for a separate one.

## Data licences

Attribution and the changes made are in `data/*/SOURCE.txt`. DOCCI is CC BY 4.0, SQuAD is CC BY-SA 4.0 (the paragraphs in `data/squad` stay under that licence).
`DESIGN.md` section 3 lists what was made by people, by simulation and with an AI assistant.
