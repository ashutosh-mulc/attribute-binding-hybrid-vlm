#!/usr/bin/env bash
# Models of other families, see "Other families" in EXTRA.md. Safe to rerun: finished questions are skipped.
#   DOWNLOAD=1 bash run_family.sh nemotron      Nemotron 3 Nano 4B (Mamba-2). About 16 GB of GPU memory. DOWNLOAD=1 is needed once, for the weights
#   bash run_family.sh olmo-hybrid              Olmo Hybrid 7B, already in the model cache. About 32 GB
#   DOWNLOAD=1 bash run_family.sh olmo3         Olmo 3 7B, about 32 GB
#   DOWNLOAD=1 bash run_family.sh gemma         Gemma 4 E4B with photographs, about 34 GB
#   DOWNLOAD=1 bash run_family.sh granite      Granite 4.0-H Micro 3B (Mamba-2), about 13 GB. The weights are in the cache where run_control.sh granite has run
#   bash run_family.sh show                     prints the results again (no GPU)
# PAIRS=3 in front of any of them makes a short test.
set -uo pipefail
cd "$(dirname "$0")"
if [ -d offline ]; then
  export PATH="$PWD/offline/bin:$PATH" UV_CACHE_DIR="$PWD/offline/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/offline/python" HF_HOME="$PWD/offline/hf" UV_OFFLINE=1 HF_HUB_OFFLINE=1
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" UV_LINK_MODE="${UV_LINK_MODE:-copy}" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "${DOWNLOAD:-0}" = 1 ]; then unset HF_HUB_OFFLINE; else export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1; fi
OUT=results_family; [ "${PAIRS:-0}" = 0 ] || OUT=results_family_test
go() { uv run --frozen python -u -m order_in_state.family --model "$1" --dtype "${DTYPE:-float32}" --pairs "${PAIRS:-0}" --out "$OUT" "${@:2}" || echo "THIS FAILED: $* (run it again, or send the last lines)"; }
show() {
  echo; echo "===== SEND THIS TEXT ====="; cat "$OUT"/*.txt 2>/dev/null
  tar czf family_results.tgz $(find "$OUT" -name "*.jsonl" -o -name "*.json" -o -name "*.txt" 2>/dev/null) 2>/dev/null && echo "If files can leave the machine, also send family_results.tgz ($(du -h family_results.tgz | cut -f1))."
}
[ -d data/squad ] || uv run --frozen ois prepare squad
both() { go "$1" --data mention squad --lengths; go "$1" --data --lengths 96 384 1536; }      # the 200 pairs first, longer inputs after them
case "${1:-}" in
  nemotron) both nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16; show ;;
  olmo-hybrid) both allenai/Olmo-Hybrid-Instruct-DPO-7B; show ;;
  olmo3) both allenai/Olmo-3-7B-Instruct; show ;;
  gemma) [ -d data/docci ] || uv run --frozen ois prepare docci; go google/gemma-4-E4B-it --data docci mention squad --lengths; show ;;
  granite) both ibm-granite/granite-4.0-h-micro; show ;;
  show) show ;;
  *) echo "nemotron, granite, olmo-hybrid, olmo3, gemma or show"; exit 1 ;;
esac
