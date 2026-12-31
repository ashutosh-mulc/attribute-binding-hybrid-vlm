#!/usr/bin/env bash
# The runs for the ACL version. One command, safe to rerun: finished questions are skipped, a failed model does not stop the rest.
#   bash run_h100.sh smoke     2 pairs on Qwen3.5-4B. Do this first.
#   bash run_h100.sh           everything, then prints digest.txt
#   bash run_h100.sh digest    only prints digest.txt again (no GPU)
#   HF_HOME=/path/to/huggingface bash run_h100.sh      if the cache is not in ~/.cache/huggingface
set -uo pipefail
cd "$(dirname "$0")"
if [ -d offline ]; then
  export PATH="$PWD/offline/bin:$PATH" UV_CACHE_DIR="$PWD/offline/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/offline/python" HF_HOME="$PWD/offline/hf" UV_OFFLINE=1 HF_HUB_OFFLINE=1
fi
# Models are read from this machine's Hugging Face cache. Nothing is downloaded unless you say DOWNLOAD=1.
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
[ "${DOWNLOAD:-0}" = 1 ] || export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export UV_LINK_MODE="${UV_LINK_MODE:-copy}" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
command -v uv >/dev/null || { echo "uv is missing. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
OIS="uv run --frozen ois"
# Only the models that do not fit a Kaggle T4 in float32. Qwen3.5 0.8B and 2B and Granite 1B run on Kaggle.
VISION="${VISION:-Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B Qwen/Qwen3-VL-4B-Instruct}"
TEXT="${TEXT-allenai/Olmo-Hybrid-Instruct-DPO-7B}"      # TEXT="" skips them
BATCH="${BATCH:-16}"; DTYPE="${DTYPE:-float32}"
FAILED=""
go() { echo; echo ">>> $*"; "$@" || FAILED="$FAILED
  $*"; }
finish() {
  echo; $OIS digest --results results_combos results --out digest.txt
  [ -z "$FAILED" ] ||  echo "THESE RUNS FAILED (run the same command again, or send me the last lines):$FAILED"
}
[ "${1:-}" = digest ] && { finish; exit; }
uv sync --frozen --inexact || exit 1        # --inexact: packages you added by hand stay
if ! $OIS cache $VISION $TEXT ${DOCCI_DIR:+--docci-dir "$DOCCI_DIR"}; then
  [ "${DOWNLOAD:-0}" = 1 ] || { echo "Stopped before using the GPU. Fix what is MISSING, or leave a model out with VISION=... or TEXT=\"\"."; exit 1; }
  $OIS fetch $VISION $TEXT || exit 1
  [ "$(ls data/docci/images | wc -l)" -ge 900 ] || $OIS prepare docci || exit 1
fi
uv run --frozen pytest -q || exit 1
$OIS doctor || exit 1
if [ "${1:-}" = smoke ]; then
  $OIS run --model Qwen/Qwen3.5-4B --preset smoke --dtype "$DTYPE" --only combos --data docci mention --batch-size 4 --out results_smoke || exit 1
  $OIS digest --results results_smoke --out digest_smoke.txt
  echo "Good if 'all' is -100 and 'err' is below 0.05. Then: bash run_h100.sh"; exit
fi
# 1. All 16 combinations of the four routes, in float32. The main new result.
for m in $VISION; do go $OIS run --model "$m" --only combos --dtype "$DTYPE" --data docci mention squad --batch-size "$BATCH" --out results_combos; done
# 2. The same on a text hybrid of another family.
for m in $TEXT; do go $OIS run --model "$m" --dtype "$DTYPE" --data mention squad --out results_combos; done
# 3. What the combinations do not cover: marks removed, another past, attention cut (phrase questions, eight order words),
#    and 2, 4, 8 inputs read apart, with and without borrowed states or labels.
for m in $VISION; do
  go $OIS run --model "$m" --only routes --brief --dtype "$DTYPE" --data mention --batch-size "$BATCH" --out results_combos
  go $OIS run --model "$m" --only apart --brief --dtype "$DTYPE" --data docci mention --batch-size "$BATCH" --out results_combos
done
finish
[ -z "$FAILED" ] && echo "All runs finished."
