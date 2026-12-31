#!/usr/bin/env bash
# One command: environment, GPU check, models, experiments, report. Safe to rerun; finished work is skipped.
set -euo pipefail
cd "$(dirname "$0")"
if [ -d offline ]; then            # made by pack_offline.sh on a machine with internet
  export PATH="$PWD/offline/bin:$PATH" UV_CACHE_DIR="$PWD/offline/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/offline/python" HF_HOME="$PWD/offline/hf"
  export UV_OFFLINE=1 HF_HUB_OFFLINE=1
fi
export HF_HOME="${HF_HOME:-$PWD/models}" UV_LINK_MODE="${UV_LINK_MODE:-copy}" TOKENIZERS_PARALLELISM=false
command -v uv >/dev/null || { echo "uv is missing. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
PRESET="${PRESET:-full}"
DATA="${DATA:-docci squad}"          # also possible: clevr gqa (after ois prepare) and drawn
MODELS="${MODELS:-Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B Qwen/Qwen3-VL-4B-Instruct}"
uv sync --frozen
if [[ " $DATA " == *" docci "* ]] && [ "$(ls data/docci/images 2>/dev/null | wc -l)" -lt 900 ]; then
  echo "DOCCI photographs are missing. Fetching them from the official archive (reads up to 7 GB, keeps 50 MB)."
  echo "No internet here? Unzip docci-photos-1.zip and docci-photos-2.zip next to this folder instead."
  uv run --frozen ois prepare docci
fi
uv run --frozen pytest -q
uv run --frozen ois doctor
uv run --frozen ois figures
for m in $MODELS; do
  [ -d "$m" ] || uv run --frozen ois fetch "$m"
  uv run --frozen ois run --model "$m" --preset "$PRESET" --data $DATA --batch-size "${BATCH:-32}"
  uv run --frozen ois report --preset "$PRESET" > /dev/null      # refreshed after every model
done
echo "Done: results/report.md and results/figures/"
