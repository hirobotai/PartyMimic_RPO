"""RPO HDMI qpos npz -> PartyMimic lean BeyondMimic npz.

Source is already 50 Hz, qpos (T, 30) = root xyz + wxyz + 23 RPO joints.
No resample, no MuJoCo FK. PartyMimic load_npz only needs pelvis (body 0) + joint_pos.

  python tools/rpo/qpos/hdmi_qpos_to_lean.py \
    --src /path/to/hdmi/soma_uniform \
    --out /path/to/hdmi/soma_uniform_bm \
    --workers 32
"""

from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

QPOS_DIM = 30
FPS = 50.0
DEFAULT_SRC = Path("data/rpo_hdmi")
DEFAULT_OUT = Path("data/rpo_hdmi_lean")


def lean_from_qpos(qpos: np.ndarray, fps: float = FPS) -> dict[str, np.ndarray]:
    qpos = np.asarray(qpos, dtype=np.float32)
    if qpos.ndim != 2 or qpos.shape[1] != QPOS_DIM:
        raise ValueError(f"expected qpos (T, {QPOS_DIM}), got {qpos.shape}")
    if qpos.shape[0] < 2:
        raise ValueError(f"need at least 2 frames, got {qpos.shape[0]}")
    return {
        "fps": np.array([fps], dtype=np.float32),
        "joint_pos": np.ascontiguousarray(qpos[:, 7:]),
        "body_pos_w": np.ascontiguousarray(qpos[:, None, :3]),
        "body_quat_w": np.ascontiguousarray(qpos[:, None, 3:7]),
    }


def _job(item: tuple[str, str]) -> tuple[str, int, str]:
    src, dst = item
    dest = Path(dst)
    if dest.is_file() and dest.stat().st_size > 0:
        return ("skip", 0, dest.name)
    try:
        with np.load(src, mmap_mode="r") as z:
            if "qpos" not in z.files:
                return ("fail", 0, f"{dest.name}: missing qpos")
            payload = lean_from_qpos(z["qpos"])
        frames = int(payload["joint_pos"].shape[0])
        tmp = dest.with_name(f".{dest.name}.tmp.npz")
        np.savez(tmp, **payload)
        os.replace(tmp, dest)
        return ("ok", frames, dest.name)
    except Exception as exc:  # noqa: BLE001
        tmp = dest.with_name(f".{dest.name}.tmp.npz")
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return ("fail", 0, f"{dest.name}: {exc}")


def _collect(src: Path) -> list[Path]:
    motions = src / "motions"
    root = motions if motions.is_dir() else src
    return sorted(root.rglob("*.npz"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--fps", type=float, default=FPS)
    args = parser.parse_args()
    src = args.src.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    files = _collect(src)
    if not files:
        raise FileNotFoundError(f"no HDMI npz under {src}")
    jobs = [(str(path), str(out / path.name)) for path in files]
    names = [path.name for path in files]
    if len(names) != len(set(names)):
        raise ValueError("HDMI clip basenames collide; refuse to flatten")

    workers = max(1, args.workers)
    converted = skipped = failed = 0
    total_frames = 0
    fails: list[str] = []
    done = 0
    chunksize = 64 if len(jobs) > 10_000 else 8
    print(f"hdmi_qpos_to_lean src={src} out={out} clips={len(jobs)} workers={workers}", flush=True)
    with Pool(workers) as pool:
        for status, frames, detail in pool.imap_unordered(_job, jobs, chunksize=chunksize):
            done += 1
            if status == "ok":
                converted += 1
                total_frames += frames
            elif status == "skip":
                skipped += 1
            else:
                failed += 1
                fails.append(detail)
            if done % 2000 == 0 or done == len(jobs):
                print(
                    f"[{done}/{len(jobs)}] converted={converted} skipped={skipped} failed={failed}",
                    flush=True,
                )

    hours = total_frames / args.fps / 3600.0 if total_frames else 0.0
    manifest = {
        "format": "partymimic_lean",
        "fps": args.fps,
        "qpos_dim": QPOS_DIM,
        "joint_dim": QPOS_DIM - 7,
        "num_motions": converted + skipped,
        "total_hours_this_pass": hours,
        "source": {
            "hdmi_dir": str(src),
            "conversion": "qpos -> fps/joint_pos/body_pos_w[0]/body_quat_w[0]",
            "resample": False,
            "fk": False,
            "converted": converted,
            "skipped": skipped,
            "failed": failed,
        },
        "fails": fails[:50],
    }
    (out / "index.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(manifest["source"], "hours_this_pass", hours, flush=True)
    if failed:
        raise SystemExit(f"failed {failed} clips")


if __name__ == "__main__":
    main()
