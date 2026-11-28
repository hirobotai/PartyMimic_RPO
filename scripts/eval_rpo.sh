#!/bin/bash
# MuJoCo eval + ONNX + optional render for an RPO HDMI run.
# Usage: HDMI=<hdmi dir> bash scripts/eval_rpo.sh <log_dir>
# Optional: CKPT=... MOTION=<one npz> PYTHON=...
set -eu
cd "$(dirname "$0")/.."
LOG_DIR=${1:?usage: HDMI=<hdmi qpos dir> bash scripts/eval_rpo.sh <log_dir>}
HDMI=${HDMI:?set HDMI to the any4hdmi qpos directory used for training}
CKPT=${CKPT:-"$LOG_DIR/last.pt"}
PYTHON=${PYTHON:-python3}
export PYTHONPATH=src
export MUJOCO_GL=${MUJOCO_GL:-egl}

"$PYTHON" -u -m partymimic.evaluate \
  --robot rpo --run_dir "$LOG_DIR" --ckpt "$CKPT" \
  --motion_dir "$HDMI" --record "$LOG_DIR/traj.npz" --out "$LOG_DIR/eval.json"

MOTION=${MOTION:-}
if [ -z "$MOTION" ]; then
  MOTION=$(find "$HDMI" -name '*.npz' | head -1)
fi
"$PYTHON" -u tools/export_onnx.py --robot rpo --ckpt "$CKPT" --motion "$MOTION" --out "$LOG_DIR/rpo.onnx"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} "$PYTHON" -u tools/play_onnx.py "$LOG_DIR/rpo.onnx" \
  --robot rpo --motion "$MOTION"

if command -v ffmpeg >/dev/null && [ -f "$LOG_DIR/traj.npz" ]; then
  "$PYTHON" -u tools/render.py "$LOG_DIR/traj.npz" "$LOG_DIR/rpo.mp4" \
    --robot rpo --seconds 4 --fps 25 --width 960 --height 540 --elevation -20 --distance 3.2 \
    --title "RPO HDMI"
fi
echo "eval json: $LOG_DIR/eval.json"
