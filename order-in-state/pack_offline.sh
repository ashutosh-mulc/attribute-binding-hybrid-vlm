#!/usr/bin/env bash
# For an H100 without internet. Run this on any Linux x86_64 machine WITH internet, then copy the whole folder over.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p offline/bin
export UV_CACHE_DIR="$PWD/offline/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/offline/python" UV_PYTHON_PREFERENCE=only-managed HF_HOME="$PWD/offline/hf"
cp "$(command -v uv)" offline/bin/
uv sync --frozen
MODELS="${MODELS:-Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B Qwen/Qwen3-VL-4B-Instruct allenai/Olmo-Hybrid-Instruct-DPO-7B}"
uv run --frozen ois fetch $MODELS
rm -rf .venv
du -sh offline
echo "Copy this whole folder to the H100 machine and run: bash run_h100.sh smoke, then bash run_h100.sh"
