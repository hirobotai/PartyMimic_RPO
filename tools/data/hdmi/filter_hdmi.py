"""Keep HDMI clips whose qpos is finite (T, 30) and max adjacent joint step <= --max-djoint rad.

This is the local soma_uniform_clean rule. Copies passing npz (skip-if-exists).

  PYTHONPATH=src python tools/data/hdmi/filter_hdmi.py \
    --src /path/to/hdmi/soma_uniform --out /path/to/hdmi/soma_uniform_clean
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

from qpos_io import QPOS_DIM, write_hdmi_manifest  # noqa: E402


def ok(path: Path, max_djoint: float) -> bool:
    with np.load(path, mmap_mode="r") as z:
        if "qpos" not in z.files:
            return False
        q = np.asarray(z["qpos"])
    if q.ndim != 2 or q.shape[1] != QPOS_DIM or q.shape[0] < 2:
        return False
    if not np.isfinite(q).all():
        return False
    d = np.abs(np.diff(q[:, 7:], axis=0))
    return float(d.max(initial=0.0)) <= max_djoint


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-djoint", type=float, default=0.5)
    args = p.parse_args()
    src = args.src.expanduser().resolve()
    out = args.out.expanduser().resolve()
    root = src / "motions" if (src / "motions").is_dir() else src
    files = sorted(root.rglob("*.npz"))
    if not files:
        raise FileNotFoundError(src)
    kept = skipped = failed = 0
    for path in files:
        rel = path.relative_to(root)
        dest = out / "motions" / rel
        if dest.is_file() and dest.stat().st_size > 0:
            skipped += 1
            continue
        if not ok(path, args.max_djoint):
            failed += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        kept += 1
    n = len(list((out / "motions").rglob("*.npz"))) if (out / "motions").is_dir() else 0
    write_hdmi_manifest(
        out,
        dataset_name="rpo_soma_uniform_clean",
        timestep=0.02,
        num_motions=n,
        extra={
            "source": str(src),
            "criterion": f"finite qpos, shape (T,{QPOS_DIM}), max adjacent joint delta <= {args.max_djoint} rad",
            "copied": kept,
            "skipped": skipped,
            "rejected": failed,
        },
    )
    print({"copied": kept, "skipped": skipped, "rejected": failed, "total": len(files), "out": n})


if __name__ == "__main__":
    main()
