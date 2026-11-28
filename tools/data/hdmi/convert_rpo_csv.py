"""RoboParty RPO BeyondMimic CSV (meters, root xyzw, 23 joints) -> any4hdmi qpos.

Default source fps is 30 (getup). Output is 50 Hz HDMI that PartyMimic load_hdmi reads.

  PYTHONPATH=src python tools/data/hdmi/convert_rpo_csv.py \
    --source-csv /path/to/getup_supin2prone.csv \
    --out-dir /path/to/hdmi/getup
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

from qpos_io import QPOS_DIM, resample_qpos, save_qpos_npz, write_hdmi_manifest  # noqa: E402


def load_csv_qpos(path: Path) -> np.ndarray:
    motion = np.loadtxt(path, delimiter=",", dtype=np.float64)
    if motion.ndim == 1:
        motion = motion[None, :]
    if motion.shape[1] != QPOS_DIM:
        raise ValueError(f"Expected {QPOS_DIM} CSV columns, got {motion.shape[1]} in {path}")
    qpos = np.zeros((len(motion), QPOS_DIM), dtype=np.float32)
    qpos[:, :3] = motion[:, :3].astype(np.float32)
    xyzw = motion[:, 3:7]
    qpos[:, 3:7] = xyzw[:, [3, 0, 1, 2]].astype(np.float32)
    n = np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
    qpos[:, 3:7] = qpos[:, 3:7] / np.maximum(n, 1e-8)
    qpos[:, 7:] = motion[:, 7:].astype(np.float32)
    if not np.isfinite(qpos).all():
        raise ValueError(f"Non-finite qpos from {path}")
    return qpos


def convert_rpo_csv(
    *,
    source_csv: Path,
    out_dir: Path,
    source_fps: float = 30.0,
    target_fps: float = 50.0,
) -> Path:
    source_csv = source_csv.expanduser().resolve()
    out_dir = out_dir.expanduser().resolve()
    if not source_csv.is_file():
        raise FileNotFoundError(source_csv)
    qpos = resample_qpos(load_csv_qpos(source_csv), source_fps, target_fps)
    destination = out_dir / "motions" / f"{source_csv.stem}.npz"
    save_qpos_npz(destination, qpos)
    write_hdmi_manifest(
        out_dir,
        dataset_name="rpo_getup",
        timestep=1.0 / float(target_fps),
        num_motions=1,
        extra={
            "source_csv": str(source_csv),
            "source_fps": float(source_fps),
            "target_fps": float(target_fps),
            "root_rot_format": "csv xyzw -> qpos wxyz",
            "conversion": "csv -> qpos",
        },
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--source-fps", type=float, default=30.0)
    parser.add_argument("--target-fps", type=float, default=50.0)
    args = parser.parse_args()
    print(
        "Wrote",
        convert_rpo_csv(
            source_csv=args.source_csv,
            out_dir=args.out_dir,
            source_fps=args.source_fps,
            target_fps=args.target_fps,
        ),
    )


if __name__ == "__main__":
    main()
