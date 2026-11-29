#!/bin/bash
# RPO + any4hdmi qpos. Usage: HDMI=/path/to/hdmi bash scripts/train_rpo.sh <log_dir> [train.py flags]
# See docs/hdmi.md. Dual GPU: --pipeline. Default --amp none (pass --amp bf16 if supported).
# Full soma_uniform is large; use a filtered subset if MotionLib does not fit.
# First compile (~15 min): add --precompile once; later runs reuse ~/.cache/partymimic/torchinductor.
set -eu
cd "$(dirname "$0")/.."
LOG_DIR=${1:?usage: HDMI=<hdmi qpos dir> bash scripts/train_rpo.sh <log_dir> [train.py flags]}
shift
HDMI=${HDMI:?set HDMI to an any4hdmi qpos dataset directory (docs/hdmi.md)}
exec bash scripts/train.sh "$LOG_DIR" --robot rpo --motion_dir "$HDMI" \
  --wrist_payload 0 --wrist_kernel 0 --amp none "$@"
