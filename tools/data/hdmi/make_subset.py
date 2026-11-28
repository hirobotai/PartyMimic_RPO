"""Symlink N HDMI clips into a subset (smoke, or a random slice of a large library).

  PYTHONPATH=src python tools/data/hdmi/make_subset.py \
    --src /path/to/hdmi/soma_uniform_clean --out /path/to/hdmi/soma_tiny --n 16
  PYTHONPATH=src python tools/data/hdmi/make_subset.py \
    --src /path/to/hdmi/soma_uniform --out /path/to/hdmi/soma_rand --n 4096 --seed 0
"""

from __future__ import annotations

import argparse
import random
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
    p.add_argument("--seed", type=int, default=None,
                   help="sample n clips uniformly from src; omit to take the first n in sorted order")
    args = p.parse_args()
    src = args.src.expanduser().resolve()
    out = args.out.expanduser().resolve()
    root = src / "motions" if (src / "motions").is_dir() else src
    files = sorted(root.rglob("*.npz"))
    if not files:
        raise FileNotFoundError(src)
    src_n = len(files)
    n = min(max(0, args.n), src_n)
    if args.seed is None:
        files = files[:n]
    else:
        files = sorted(random.Random(args.seed).sample(files, n))
    dest_root = out / "motions"
    dest_root.mkdir(parents=True, exist_ok=True)
    for path in files:
        dest = dest_root / path.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        dest.symlink_to(path)
    write_hdmi_manifest(
        out,
        dataset_name="rpo_soma_subset",
        timestep=0.02,
        num_motions=len(files),
        extra={"source": str(src), "n": len(files), "src_n": src_n, "seed": args.seed,
               "links": [str(p.relative_to(root)) for p in files]},
    )
    print({"n": len(files), "seed": args.seed, "src_n": src_n, "out": str(out)})


if __name__ == "__main__":
    main()
