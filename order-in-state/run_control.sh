#!/usr/bin/env bash
# Control runs, see CONTROL.md. Safe to rerun: finished questions are skipped. Same environment and model cache as run_h100.sh.
#   bash run_control.sh smoke      two pairs of photographs on Qwen3.5-4B, a few minutes. Do this first.
#   bash run_control.sh            experiments A and B: Qwen3.5 4B and 9B first, then 0.8B, 2B and Olmo Hybrid
#   bash run_control.sh granite    experiment C: Granite 4.0-H Micro, Tiny, Small. Needs the weights: DOWNLOAD=1 bash run_control.sh granite
#   bash run_control.sh show       prints the results again (no GPU)
#   MODELS="Qwen/Qwen3.5-9B" DATA="docci" bash run_control.sh      one piece, for several pods. Put the results folders together afterwards
set -uo pipefail
cd "$(dirname "$0")"
if [ -d offline ]; then
  export PATH="$PWD/offline/bin:$PATH" UV_CACHE_DIR="$PWD/offline/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/offline/python" HF_HOME="$PWD/offline/hf" UV_OFFLINE=1 HF_HUB_OFFLINE=1
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" UV_LINK_MODE="${UV_LINK_MODE:-copy}" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ "${DOWNLOAD:-0}" = 1 ] || export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
CONTROL="uv run --frozen python -m order_in_state.control --batch-size ${BATCH:-8}"; OIS="uv run --frozen ois"; FAILED=""
go() { echo; echo ">>> $*"; "$@" || FAILED="$FAILED
  $*"; }
show() {
  echo; echo "===== SEND THIS TEXT ====="
  cat results_control/*/control/*/control.txt 2>/dev/null
  [ -d results_granite ] && $OIS digest --results results_granite --out digest_granite.txt
  tar czf control_results.tgz $(ls -d results_control/*/control/*/control.json results_control/*/control/*/control.txt results_granite/*/full/*/combos.jsonl results_granite/*/full/*/locate.jsonl 2>/dev/null) 2>/dev/null && echo "If files can leave the machine, also send control_results.tgz ($(du -h control_results.tgz | cut -f1))."
  [ -z "$FAILED" ] || echo "THESE FAILED (run the same command again, or send the last lines):$FAILED"
}
case "${1:-}" in
  smoke) $CONTROL --model Qwen/Qwen3.5-4B --data docci --pairs 2 --out results_smoke || exit 1
    echo "Good if 'own entries give the usual answer within' is below 0.05. Then: bash run_control.sh" ;;
  show) show ;;
  granite)
    for m in ${MODELS:-ibm-granite/granite-4.0-h-micro ibm-granite/granite-4.0-h-tiny ibm-granite/granite-4.0-h-small}; do
      case "$m" in *small*) T="${DTYPE:-bfloat16}" ;; *) T="${DTYPE:-float32}" ;; esac      # Small has 32B parameters: 64 GB in bfloat16
      [ "${DOWNLOAD:-0}" = 1 ] && go $OIS fetch "$m"
      go $OIS run --model "$m" --dtype "$T" --data mention squad --out results_granite       # all combinations, and where the mark is
      go $CONTROL --model "$m" --dtype "$T" --data mention squad
    done; show ;;
  "")
    for d in ${DATA:-docci mention squad}; do for m in ${MODELS:-Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B}; do go $CONTROL --model "$m" --data "$d"; done; done
    [ -n "${MODELS:-}" ] || { for m in Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B; do go $CONTROL --model "$m"; done; go $CONTROL --model allenai/Olmo-Hybrid-Instruct-DPO-7B --data mention squad; }
    show ;;
  *) echo "smoke, granite, show, or nothing"; exit 1 ;;
esac
