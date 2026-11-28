#!/bin/bash
# RPO + any4hdmi qpos. Usage: bash scripts/train_rpo.sh <log_dir> [train.py flags]
# Default motion dir is soma_uniform HDMI. RPO has no wrists: payload/kernel stay off.
set -eu
cd "$(dirname "$0")/.."
LOG_DIR=${1:?usage: bash scripts/train_rpo.sh <log_dir> [train.py flags]}
shift
HDMI=${HDMI:?set HDMI to an any4hdmi qpos dataset directory (docs/hdmi.md)}
exec bash scripts/train.sh "$LOG_DIR" --robot rpo --motion_dir "$HDMI" \
  --wrist_payload 0 --wrist_kernel 0 "$@"
