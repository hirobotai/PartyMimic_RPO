"""SOMA Retargeter RPO CSVs (cm + euler deg, 120 Hz) -> any4hdmi qpos npz at 50 Hz.

Does not import any4hdmi or mimic-lite. PartyMimic trains on the result with load_hdmi.

  PYTHONPATH=src python tools/data/hdmi/convert_rpo_soma.py \
    --csv-dir /path/to/rpo_uniform_csv \
    --out-dir /path/to/hdmi/soma_uniform
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

from partymimic.rpo.rpo_constants import JOINT_NAMES  # noqa: E402
from qpos_io import QPOS_DIM, resample_qpos, save_qpos_npz, write_hdmi_manifest  # noqa: E402

try:
    from tqdm import tqdm
except ImportError:  # noqa: BLE001
    def tqdm(x, **_k):  # type: ignore[misc]
        return x

SOMA_SOURCE_FPS = 120.0
DEFAULT_TARGET_FPS = 50.0
EXPECTED_COLUMNS = 1 + 6 + len(JOINT_NAMES)


def euler_xyz_deg_to_wxyz(deg: np.ndarray) -> np.ndarray:
    a = np.deg2rad(np.asarray(deg, dtype=np.float64))
    hx, hy, hz = 0.5 * a[:, 0], 0.5 * a[:, 1], 0.5 * a[:, 2]
    cx, cy, cz = np.cos(hx), np.cos(hy), np.cos(hz)
    sx, sy, sz = np.sin(hx), np.sin(hy), np.sin(hz)
    qx = sx * cy * cz - cx * sy * sz
    qy = cx * sy * cz + sx * cy * sz
    qz = cx * cy * sz - sx * sy * cz
    qw = cx * cy * cz + sx * sy * sz
    return np.stack((qw, qx, qy, qz), axis=-1).astype(np.float32)


def load_soma_csv_qpos(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    if header[7:] != list(JOINT_NAMES):
        raise ValueError(f"Unexpected SOMA joint columns in {path}: {header[7:]}")
    rows = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[None, :]
    if rows.ndim != 2 or rows.shape[1] != EXPECTED_COLUMNS:
        raise ValueError(f"Expected shape (T, {EXPECTED_COLUMNS}), got {rows.shape} in {path}")
    qpos = np.zeros((len(rows), QPOS_DIM), dtype=np.float32)
    qpos[:, :3] = (rows[:, 1:4] * 0.01).astype(np.float32)
    qpos[:, 3:7] = euler_xyz_deg_to_wxyz(rows[:, 4:7])
    qpos[:, 7:] = np.deg2rad(rows[:, 7:]).astype(np.float32)
    n = np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
    if np.any(n <= 1e-8):
        raise ValueError(f"Zero root quaternion in {path}")
    qpos[:, 3:7] = qpos[:, 3:7] / n
    if not np.isfinite(qpos).all():
        raise ValueError(f"Non-finite qpos from {path}")
    return qpos


def convert_rpo_soma(
    *,
    csv_dir: Path,
    out_dir: Path,
    source_fps: float = SOMA_SOURCE_FPS,
    target_fps: float = DEFAULT_TARGET_FPS,
    max_motions: int | None = None,
) -> dict[str, int]:
    csv_dir = csv_dir.expanduser().resolve()
    out_dir = out_dir.expanduser().resolve()
    if not csv_dir.is_dir():
        raise FileNotFoundError(csv_dir)
    csv_paths = sorted(csv_dir.rglob("*.csv"))
    if max_motions is not None:
        csv_paths = csv_paths[: max(0, max_motions)]
    if not csv_paths:
        raise FileNotFoundError(f"No SOMA CSVs under {csv_dir}")

    converted = skipped = failed = 0
    total_frames = 0
    for path in tqdm(csv_paths, desc="SOMA CSV -> qpos", unit="clip"):
        relative = path.relative_to(csv_dir).with_suffix(".npz")
        destination = out_dir / "motions" / relative
        if destination.is_file() and destination.stat().st_size > 0:
            skipped += 1
            continue
        try:
            qpos = resample_qpos(load_soma_csv_qpos(path), source_fps, target_fps)
            save_qpos_npz(destination, qpos)
            converted += 1
            total_frames += int(qpos.shape[0])
        except Exception as error:  # noqa: BLE001
            failed += 1
            msg = f"FAIL {path}: {error}"
            writer = getattr(tqdm, "write", print)
            writer(msg)

    npz_n = len(list((out_dir / "motions").rglob("*.npz"))) if (out_dir / "motions").is_dir() else 0
    write_hdmi_manifest(
        out_dir,
        dataset_name="rpo_soma_uniform",
        timestep=1.0 / float(target_fps),
        num_motions=npz_n,
        extra={
            "source_csv_dir": str(csv_dir),
            "source_fps": float(source_fps),
            "target_fps": float(target_fps),
            "root_rot_format": "euler xyz deg -> qpos wxyz",
            "units": "cm -> m, deg -> rad",
            "conversion": "soma csv -> qpos",
            "converted": converted,
            "skipped": skipped,
            "failed": failed,
            "frames_this_pass": total_frames,
        },
    )
    return {"converted": converted, "skipped": skipped, "failed": failed, "total": len(csv_paths)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--source-fps", type=float, default=SOMA_SOURCE_FPS)
    parser.add_argument("--target-fps", type=float, default=DEFAULT_TARGET_FPS)
    parser.add_argument("--max-motions", type=int, default=None)
    args = parser.parse_args()
    print(
        convert_rpo_soma(
            csv_dir=args.csv_dir,
            out_dir=args.out_dir,
            source_fps=args.source_fps,
            target_fps=args.target_fps,
            max_motions=args.max_motions,
        )
    )


if __name__ == "__main__":
    main()
