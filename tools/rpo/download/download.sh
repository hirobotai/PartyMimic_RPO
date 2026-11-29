#!/bin/bash
# Download BONES-SEED motion archives for the RPO HDMI path. No tokens in this script.
# Usage: bash tools/rpo/download/download.sh [--file soma_uniform.tar.gz] [--out-dir DIR] [--source modelscope|hf] [--extract]
set -euo pipefail
cd "$(dirname "$0")/../../.."
FILE=soma_uniform.tar.gz
OUT_DIR=${HDMI_SEED_DIR:-../any4hdmi/data/seed}
SOURCE=modelscope
EXTRACT=()
PARTS=8
while [ $# -gt 0 ]; do
  case "$1" in
    --file) FILE=$2; shift 2 ;;
    --out-dir) OUT_DIR=$2; shift 2 ;;
    --source) SOURCE=$2; shift 2 ;;
    --parts) PARTS=$2; shift 2 ;;
    --extract) EXTRACT=(--extract); shift ;;
    -h|--help) sed -n '2,3p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done
PYTHONPATH=src ${PYTHON:-python3} tools/rpo/download/download_seed.py \
  --file "$FILE" --out-dir "$OUT_DIR" --source "$SOURCE" --parts "$PARTS" "${EXTRACT[@]}"
