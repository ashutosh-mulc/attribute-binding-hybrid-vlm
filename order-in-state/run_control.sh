#!/usr/bin/env bash
# Control runs, see CONTROL.md. Safe to rerun: finished questions are skipped. Uses the same environment and model cache as run_h100.sh.
#   bash run_control.sh smoke     2 pairs of photographs on Qwen3.5-4B, a few minutes. Do this first.
#   bash run_control.sh           4B and 9B, photographs first
#   MODELS="Qwen/Qwen3.5-9B" DATA="docci" bash run_control.sh      one piece, for several pods
set -uo pipefail
cd "$(dirname "$0")"
if [ -d offline ]; then
  export PATH="$PWD/offline/bin:$PATH" UV_CACHE_DIR="$PWD/offline/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/offline/python" HF_HOME="$PWD/offline/hf" UV_OFFLINE=1 HF_HUB_OFFLINE=1
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" UV_LINK_MODE="${UV_LINK_MODE:-copy}" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ "${DOWNLOAD:-0}" = 1 ] || export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
CONTROL="uv run --frozen python -m order_in_state.control --dtype float32 --batch-size ${BATCH:-8}"
if [ "${1:-}" = smoke ]; then
  $CONTROL --model Qwen/Qwen3.5-4B --data docci --pairs 2 --out results_smoke || exit 1
  echo "Good if 'own entries give the usual answer within' is below 0.05. Then: bash run_control.sh"; exit
fi
for d in ${DATA:-docci mention squad}; do
  for m in ${MODELS:-Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B}; do
    echo; echo ">>> $m $d"; $CONTROL --model "$m" --data "$d" --out results_control || echo "FAILED: $m $d. Run the same command again."
  done
done
echo; echo "===== SEND THIS TEXT ====="; cat results_control/*/control/*/control.txt
tar czf control_results.tgz results_control/*/control/*/control.json results_control/*/control/*/control.txt && echo "and, if it can leave the machine: control_results.tgz ($(du -h control_results.tgz | cut -f1))"
