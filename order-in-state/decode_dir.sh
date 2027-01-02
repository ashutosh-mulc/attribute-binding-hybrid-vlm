#!/bin/bash
# Usage: decode_dir.sh <output.txt> [destination_directory]
# Extract trusted archives only. Existing destination files may be overwritten.
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: $(basename "$0") <output.txt> [dest_dir]" >&2
    exit 1
fi
INPUT_FILE=$1
DEST_DIR=${2:-.}
[ -f "$INPUT_FILE" ] || { printf "Error: '%s' not found\n" "$INPUT_FILE" >&2; exit 1; }
WORK_DIR=$(mktemp -d)
trap 'rm -rf -- "$WORK_DIR"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Validate the complete base64/xz stream and tar listing before extracting.
# This also supports archives produced by the original encoder.
grep -v '^#' -- "$INPUT_FILE" | base64 -d | xz -d > "$WORK_DIR/archive.tar"
tar -tf "$WORK_DIR/archive.tar" > /dev/null
mkdir -p -- "$DEST_DIR"
tar -xf "$WORK_DIR/archive.tar" -C "$DEST_DIR"
printf 'Decode complete. See: %s\n  Source: %s\n' "$DEST_DIR" "$INPUT_FILE"
