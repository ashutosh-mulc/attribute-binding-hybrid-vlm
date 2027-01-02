#!/usr/bin/env bash
# The three further tests of EXTRA.md. Safe to rerun: finished questions are skipped. Same environment and model cache as run_control.sh.
#   bash run_extra.sh smoke                 two pairs of photographs on Qwen3.5-4B, a minute or two
#   bash run_extra.sh                       Qwen3.5 9B: removal, open question, length
#   DOWNLOAD=1 bash run_extra.sh vl         attention-only control, Qwen3-VL 8B. DOWNLOAD=1 is needed once, for the weights
#   MODELS="Qwen/Qwen3.5-4B" bash run_extra.sh      another size
#   bash run_extra.sh show                  prints the results again (no GPU)
set -uo pipefail
cd "$(dirname "$0")"
if [ -d offline ]; then
  export PATH="$PWD/offline/bin:$PATH" UV_CACHE_DIR="$PWD/offline/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/offline/python" HF_HOME="$PWD/offline/hf" UV_OFFLINE=1 HF_HUB_OFFLINE=1
fi
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" UV_LINK_MODE="${UV_LINK_MODE:-copy}" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ "${DOWNLOAD:-0}" = 1 ] || export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
EXTRA="uv run --frozen python -m order_in_state.extra --batch-size ${BATCH:-8} --dtype ${DTYPE:-float32}"; OIS="uv run --frozen ois"; FAILED=""
go() { echo; echo ">>> $*"; "$@" || FAILED="$FAILED
  $*"; }
show() {
  echo; echo "===== SEND THIS TEXT ====="
  cat results_extra/*.txt 2>/dev/null
  tar czf extra_results.tgz $(find results_extra -name "*.jsonl" -o -name "*.json" -o -name "*.txt" 2>/dev/null) 2>/dev/null && echo "If files can leave the machine, also send extra_results.tgz ($(du -h extra_results.tgz | cut -f1))."
  [ -z "$FAILED" ] || echo "THESE FAILED (run the same command again, or send the last lines):$FAILED"
}
three() { for t in removal open length; do go $EXTRA --model "$1" --tests $t --out results_extra; done; }
case "${1:-}" in
  smoke) $EXTRA --model Qwen/Qwen3.5-4B --tests removal --data docci --pairs 3 --out results_smoke_extra ;;
  show) show ;;
  vl)
    for m in ${MODELS:-Qwen/Qwen3-VL-8B-Instruct}; do
      [ "${DOWNLOAD:-0}" = 1 ] && go $OIS fetch "$m"
      go $OIS run --model "$m" --dtype "${DTYPE:-float32}" --data docci mention squad --only combos --out results_extra
      three "$m"
    done; show ;;
  "") for m in ${MODELS:-Qwen/Qwen3.5-9B}; do three "$m"; done; show ;;
  *) echo "smoke, vl, show, or nothing"; exit 1 ;;
esac
