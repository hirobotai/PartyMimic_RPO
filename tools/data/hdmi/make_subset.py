"""Symlink N HDMI clips into a tiny dataset (smoke / short compile).

  PYTHONPATH=src python tools/data/hdmi/make_subset.py \
    --src /path/to/hdmi/soma_uniform_clean --out /path/to/hdmi/soma_tiny --n 16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))

from qpos_io import write_hdmi_manifest  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=16)
    args = p.parse_args()
    src = args.src.expanduser().resolve()
    out = args.out.expanduser().resolve()
    root = src / "motions" if (src / "motions").is_dir() else src
    files = sorted(root.rglob("*.npz"))[: max(0, args.n)]
    if not files:
        raise FileNotFoundError(src)
    dest_root = out / "motions"
    dest_root.mkdir(parents=True, exist_ok=True)
    for path in files:
        dest = dest_root / path.name
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        dest.symlink_to(path)
    write_hdmi_manifest(
        out,
        dataset_name="rpo_soma_tiny",
        timestep=0.02,
        num_motions=len(files),
        extra={"source": str(src), "n": len(files), "links": [p.name for p in files]},
    )
    print({"n": len(files), "out": str(out)})


if __name__ == "__main__":
    main()
