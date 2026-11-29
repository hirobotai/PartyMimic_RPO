"""BVH -> body-local SOMA joints, packed like the HDMI qpos mmap.

Same 26 joints as SONIC's extract_soma_joints_from_bvh: hips-relative, centimetres
to metres, Y-up to Z-up. Time base matches qpos_io.resample_qpos (120 Hz -> 50 Hz
interpolation), so frame i lines up with .pm_qpos row i.

Writes one memmap, not one file per clip:

  .pm_soma.npy       (N, 26, 3) float32
  .pm_soma_quat.npy  (N, 4)     float32  hips quat wxyz, still Y-up

The row offsets are the existing .pm_qpos_off.npy. Parsing the motion text is the
cost; a GPU does not read it any faster. The bulk conversion is the Rust binary
`tools/rpo/body/pack` (same numbers as this checker, one mmap at the end):

  cargo build --release --manifest-path tools/rpo/body/pack/Cargo.toml --target-dir tools/rpo/body/pack/target
  tools/rpo/body/pack/target/release/soma_pack pack \\
    --bvh-root /path/to/bvh --qpos-root /path/to/hdmi/soma_uniform \\
    --out /path/to/hdmi/soma_uniform --threads 32
"""

from __future__ import annotations

import argparse
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np


def _slerp_wxyz(q: np.ndarray, src_t: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
    """Same hemisphere-aware slerp as qpos_io.resample_qpos, so the time grid matches."""
    xyzw = np.asarray(q[:, [1, 2, 3, 0]], dtype=np.float64)
    dots = np.sum(xyzw[1:] * xyzw[:-1], axis=1)
    flip = np.ones(len(xyzw), dtype=np.float64)
    for i in range(1, len(xyzw)):
        flip[i] = -flip[i - 1] if dots[i - 1] < 0.0 else flip[i - 1]
    xyzw = xyzw * flip[:, None]
    idx = np.clip(np.searchsorted(src_t, dst_t, side="right") - 1, 0, len(src_t) - 2)
    t0, t1 = src_t[idx], src_t[idx + 1]
    u = np.clip((dst_t - t0) / np.maximum(t1 - t0, 1e-12), 0.0, 1.0)
    a, b = xyzw[idx], xyzw[idx + 1]
    d = np.clip(np.sum(a * b, axis=1), -1.0, 1.0)
    omega = np.arccos(d)
    s = np.sin(omega)
    small = s < 1e-8
    w0 = np.where(small, 1.0 - u, np.sin((1.0 - u) * omega) / np.maximum(s, 1e-12))
    w1 = np.where(small, u, np.sin(u * omega) / np.maximum(s, 1e-12))
    out = w0[:, None] * a + w1[:, None] * b
    n = np.linalg.norm(out, axis=1, keepdims=True)
    out = out / np.maximum(n, 1e-8)
    return out[:, [3, 0, 1, 2]].astype(np.float32)

SOMA_JOINTS = (
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Head",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftHandThumb1",
    "LeftHandMiddle1",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "RightHandThumb1",
    "RightHandMiddle1",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
)
SOURCE_FPS = 120.0
TARGET_FPS = 50.0


def _euler_zyx(deg: np.ndarray) -> np.ndarray:
    """Extrinsic ZYX, the BVH channel order Zrotation Yrotation Xrotation. (T, 3) -> (T, 3, 3)."""
    a = np.deg2rad(deg.astype(np.float32, copy=False))
    z, y, x = a[:, 0], a[:, 1], a[:, 2]
    cz, sz = np.cos(z), np.sin(z)
    cy, sy = np.cos(y), np.sin(y)
    cx, sx = np.cos(x), np.sin(x)
    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx
    return np.stack((r00, r01, r02, r10, r11, r12, r20, r21, r22), axis=-1).reshape(-1, 3, 3)


def _mat_to_xyzw(rot: np.ndarray) -> np.ndarray:
    """(T, 3, 3) -> (T, 4) xyzw. Shepperd, all four branches vectorized."""
    m = rot.astype(np.float64, copy=False)
    q = np.empty((m.shape[0], 4), dtype=np.float64)
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    c0 = tr > 0.0
    c1 = (~c0) & (m[:, 0, 0] >= m[:, 1, 1]) & (m[:, 0, 0] >= m[:, 2, 2])
    c2 = (~c0) & (~c1) & (m[:, 1, 1] >= m[:, 2, 2])
    c3 = ~(c0 | c1 | c2)

    def _s(mask: np.ndarray, diag: np.ndarray) -> np.ndarray:
        return np.maximum(np.sqrt(np.maximum(diag, 0.0)) * 2.0, 1e-12)

    s = _s(c0, tr[c0] + 1.0)
    q[c0, 3] = 0.25 * s
    q[c0, 0] = (m[c0, 2, 1] - m[c0, 1, 2]) / s
    q[c0, 1] = (m[c0, 0, 2] - m[c0, 2, 0]) / s
    q[c0, 2] = (m[c0, 1, 0] - m[c0, 0, 1]) / s

    def _fill(mask: np.ndarray, a: int, b: int, c: int) -> None:
        s_ = _s(mask, m[mask, a, a] - m[mask, b, b] - m[mask, c, c] + 1.0)
        q[mask, a] = 0.25 * s_
        q[mask, 3] = (m[mask, c, b] - m[mask, b, c]) / s_
        q[mask, b] = (m[mask, b, a] + m[mask, a, b]) / s_
        q[mask, c] = (m[mask, c, a] + m[mask, a, c]) / s_

    _fill(c1, 0, 1, 2)
    _fill(c2, 1, 2, 0)
    _fill(c3, 2, 0, 1)
    n = np.linalg.norm(q, axis=1, keepdims=True)
    return (q / np.maximum(n, 1e-12)).astype(np.float32)


def _resample_linear(values: np.ndarray, source_fps: float, target_fps: float) -> np.ndarray:
    length = int(values.shape[0])
    if abs(source_fps - target_fps) < 1e-6 or length <= 1:
        return np.asarray(values, dtype=np.float32)
    new_len = max(1, int(math.floor((length - 1) / float(source_fps) * float(target_fps) + 1e-9)) + 1)
    src_t = np.arange(length, dtype=np.float64) / float(source_fps)
    dst_t = np.clip(np.arange(new_len, dtype=np.float64) / float(target_fps), src_t[0], src_t[-1])
    i0 = np.clip(np.searchsorted(src_t, dst_t, side="right") - 1, 0, length - 2)
    span = np.maximum(src_t[i0 + 1] - src_t[i0], 1e-12)
    u = np.clip((dst_t - src_t[i0]) / span, 0.0, 1.0).astype(np.float32)
    flat = np.asarray(values, dtype=np.float32).reshape(length, -1)
    out = (1.0 - u)[:, None] * flat[i0] + u[:, None] * flat[i0 + 1]
    return out.reshape(new_len, *values.shape[1:])


def _parse(path: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    raw = path.read_bytes()
    cut = raw.find(b"MOTION")
    if cut < 0:
        raise ValueError(f"no MOTION in {path}")
    names: list[str] = []
    parent: list[int] = []
    offsets: list[list[float]] = []
    chans: list[list[str]] = []
    stack: list[int] = []
    for line in raw[:cut].splitlines():
        s = line.strip()
        if s.startswith(b"ROOT ") or s.startswith(b"JOINT "):
            parent.append(stack[-1] if stack else -1)
            names.append(s.split()[1].decode())
            offsets.append([0.0, 0.0, 0.0])
            chans.append([])
            stack.append(len(names) - 1)
        elif s.startswith(b"OFFSET") and stack:
            offsets[stack[-1]] = [float(x) for x in s.split()[1:4]]
        elif s.startswith(b"CHANNELS") and stack:
            parts = s.split()
            chans[stack[-1]] = [p.decode() for p in parts[2 : 2 + int(parts[1])]]
        elif s == b"}" and stack:
            stack.pop()
    frames_at = raw.find(b"Frames:", cut)
    time_at = raw.find(b"Frame Time:", frames_at)
    data_at = raw.find(b"\n", time_at) + 1
    n_frames = int(raw[frames_at:time_at].split(b":")[1])
    frame_time = float(raw[time_at:data_at].split(b":")[1])
    motion = np.fromstring(raw[data_at:], sep=" ", dtype=np.float32)
    n_ch = sum(len(c) for c in chans)
    if motion.size != n_frames * n_ch:
        raise ValueError(f"{path}: expected {n_frames}x{n_ch} channels, got {motion.size}")
    return (
        names,
        np.asarray(parent, dtype=np.int32),
        np.asarray(offsets, dtype=np.float32),
        motion.reshape(n_frames, n_ch),
        chans,
        frame_time,
    )


def _layout(names: list[str], chans: list[list[str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    parent_names = {n: i for i, n in enumerate(names)}
    try:
        keep = np.asarray([parent_names[n] for n in SOMA_JOINTS], dtype=np.int32)
    except KeyError as exc:
        raise ValueError(f"BVH is missing {exc}") from exc
    rot_cols = np.full((len(names), 3), -1, dtype=np.int32)
    pos_cols = np.full((len(names), 3), -1, dtype=np.int32)
    cursor = 0
    for j, ch in enumerate(chans):
        for name in ch:
            if name == "Xposition":
                pos_cols[j, 0] = cursor
            elif name == "Yposition":
                pos_cols[j, 1] = cursor
            elif name == "Zposition":
                pos_cols[j, 2] = cursor
            elif name == "Zrotation":
                rot_cols[j, 0] = cursor
            elif name == "Yrotation":
                rot_cols[j, 1] = cursor
            elif name == "Xrotation":
                rot_cols[j, 2] = cursor
            else:
                raise ValueError(f"unexpected channel {name}")
            cursor += 1
    if np.any(rot_cols < 0):
        raise ValueError("a joint is missing Z/Y/X rotation")
    return keep, rot_cols, pos_cols


def joints_from_bvh(path: Path, source_fps: float = SOURCE_FPS, target_fps: float = TARGET_FPS):
    """(T, 26, 3) Z-up metres, hips at the origin, and (T, 4) Y-up wxyz hips quat, at target_fps."""
    names, parent, offsets, motion, chans, frame_time = _parse(path)
    if abs(round(1.0 / frame_time) - source_fps) > 0.5:
        raise ValueError(f"{path}: frame time {frame_time} is not {source_fps} Hz")
    keep, rot_cols, pos_cols = _layout(names, chans)
    need = set(int(i) for i in keep)
    for i in list(need):
        j = i
        while j >= 0:
            need.add(j)
            j = int(parent[j])
    order = [j for j in range(len(names)) if j in need]
    t = motion.shape[0]
    local = np.broadcast_to(offsets, (t, len(names), 3)).copy()
    has = pos_cols[:, 0] >= 0
    for axis in range(3):
        local[:, has, axis] = motion[:, pos_cols[has, axis]]
    world_p = np.empty((t, len(names), 3), dtype=np.float32)
    world_r = np.empty((t, len(names), 3, 3), dtype=np.float32)
    for j in order:
        rot = _euler_zyx(motion[:, rot_cols[j]])
        p = int(parent[j])
        if p < 0:
            world_p[:, j] = local[:, j]
            world_r[:, j] = rot
        else:
            world_p[:, j] = world_p[:, p] + np.einsum("tij,tj->ti", world_r[:, p], local[:, j])
            world_r[:, j] = np.einsum("tij,tjk->tik", world_r[:, p], rot)
    pos = world_p[:, keep] / 100.0
    pos = pos - pos[:, :1]
    y = pos[..., 1].copy()
    pos[..., 1] = -pos[..., 2]
    pos[..., 2] = y
    quat_xyzw = _mat_to_xyzw(world_r[:, keep[0]])
    quat_wxyz = quat_xyzw[:, [3, 0, 1, 2]]
    pos_r = _resample_linear(pos, source_fps, target_fps)
    length = int(quat_wxyz.shape[0])
    new_len = pos_r.shape[0]
    src_t = np.arange(length, dtype=np.float64) / float(source_fps)
    dst_t = np.clip(np.arange(new_len, dtype=np.float64) / float(target_fps), src_t[0], src_t[-1])
    quat_r = _slerp_wxyz(quat_wxyz, src_t, dst_t) if new_len != length else quat_wxyz
    return np.ascontiguousarray(pos_r, dtype=np.float32), np.ascontiguousarray(quat_r, dtype=np.float32)


_PACK = None
_QUAT = None
_OFF = None


def _worker(job: tuple[int, str]) -> tuple[int, int]:
    index, path = job
    pos, quat = joints_from_bvh(Path(path))
    a, b = int(_OFF[index]), int(_OFF[index + 1])
    if pos.shape != (b - a, len(SOMA_JOINTS), 3) or quat.shape != (b - a, 4):
        raise ValueError(f"{path}: resampled {pos.shape[0]} frames, qpos has {b - a}")
    if _PACK is not None:
        _PACK[a:b] = pos
        _QUAT[a:b] = quat
    return index, int(pos.shape[0])


def _init_pack(pack_path: str, quat_path: str, off_path: str) -> None:
    global _PACK, _QUAT, _OFF
    _OFF = np.load(off_path)
    _PACK = np.load(pack_path, mmap_mode="r+")
    _QUAT = np.load(quat_path, mmap_mode="r+")


def _check_scipy(path: Path) -> None:
    from scipy.spatial.transform import Rotation as R

    names, parent, offsets, motion, chans, _ = _parse(path)
    keep, rot_cols, pos_cols = _layout(names, chans)
    j = int(keep[0])
    got = _euler_zyx(motion[:8, rot_cols[j]])
    exp = R.from_euler("ZYX", motion[:8, rot_cols[j]], degrees=True).as_matrix().astype(np.float32)
    err = float(np.max(np.abs(got - exp)))
    if err > 1e-5:
        raise SystemExit(f"euler mismatch {err}")
    pos, quat = joints_from_bvh(path)
    if not np.isfinite(pos).all() or not np.isfinite(quat).all():
        raise SystemExit("non-finite joints")
    if float(np.max(np.abs(pos[:, 0]))) > 1e-5:
        raise SystemExit("hips is not at the origin")
    print(f"check {path.name}: euler {err:.2e}, frames {pos.shape[0]}, hips max {float(np.max(np.abs(pos[:, 0]))):.2e}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bvh-root", type=Path, required=True)
    parser.add_argument("--qpos-root", type=Path, required=True, help="HDMI dataset root (contains motions/ and .pm_qpos_off.npy)")
    parser.add_argument("--limit", type=int, default=0, help="first N clips only; 0 = all")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--write", action="store_true", help="fill .pm_soma.npy and .pm_soma_quat.npy")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    bvh_root = args.bvh_root.expanduser().resolve()
    qpos_root = args.qpos_root.expanduser().resolve()
    off_path = qpos_root / ".pm_qpos_off.npy"
    off = np.load(off_path)
    npz = sorted((qpos_root / "motions").rglob("*.npz"))
    if len(npz) + 1 != off.shape[0]:
        raise SystemExit(f"{len(npz)} npz vs offset table {off.shape[0] - 1}")
    n = len(npz) if args.limit <= 0 else min(args.limit, len(npz))
    jobs = []
    for i, path in enumerate(npz[:n]):
        bvh = bvh_root / path.relative_to(qpos_root / "motions").with_suffix(".bvh")
        if not bvh.is_file():
            raise SystemExit(f"missing {bvh}")
        jobs.append((i, str(bvh)))
    if args.check:
        _check_scipy(Path(jobs[0][1]))
    pack_path = qpos_root / ".pm_soma.npy"
    quat_path = qpos_root / ".pm_soma_quat.npy"
    if args.write:
        if args.limit > 0:
            raise SystemExit("--write fills the full table; drop --limit")
        total = int(off[-1])
        for path, shape in (
            (pack_path, (total, len(SOMA_JOINTS), 3)),
            (quat_path, (total, 4)),
        ):
            tmp = path.with_suffix(".npy.tmp")
            if tmp.exists():
                tmp.unlink()
            mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
            mm.flush()
            del mm
            os.replace(tmp, path)
        init = (_init_pack, (str(pack_path), str(quat_path), str(off_path)))
    else:
        def _init_off(off_path: str) -> None:
            global _OFF
            _OFF = np.load(off_path)

        init = (_init_off, (str(off_path),))
    workers = args.workers or min(32, os.cpu_count() or 8)
    t0 = time.time()
    done = 0
    frames = 0
    with Pool(workers, initializer=init[0], initargs=init[1]) as pool:
        for _index, n_frames in pool.imap_unordered(_worker, jobs, chunksize=8):
            done += 1
            frames += n_frames
            if done % 64 == 0 or done == n:
                dt = time.time() - t0
                print(f"soma: {done}/{n} clips, {frames} frames, {done / dt:.1f} clips/s", flush=True)
    dt = time.time() - t0
    print(f"soma: {done} clips in {dt:.1f}s ({done / max(dt, 1e-6):.1f} clips/s), write={args.write}", flush=True)


if __name__ == "__main__":
    main()
