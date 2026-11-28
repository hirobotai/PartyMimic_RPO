"""Shared HDMI qpos helpers (50 Hz npz + format_version 2 manifest)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from partymimic.rpo.rpo_constants import JOINT_NAMES

QPOS_DIM = 7 + len(JOINT_NAMES)


def slerp_wxyz(q: np.ndarray, src_t: np.ndarray, dst_t: np.ndarray) -> np.ndarray:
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


def resample_qpos(qpos: np.ndarray, source_fps: float, target_fps: float) -> np.ndarray:
    if abs(source_fps - target_fps) < 1e-6 or len(qpos) <= 1:
        return np.asarray(qpos, dtype=np.float32)
    length = int(qpos.shape[0])
    new_len = max(1, int(math.floor((length - 1) / float(source_fps) * float(target_fps) + 1e-9)) + 1)
    src_t = np.arange(length, dtype=np.float64) / float(source_fps)
    dst_t = np.clip(np.arange(new_len, dtype=np.float64) / float(target_fps), src_t[0], src_t[-1])
    out = np.empty((new_len, qpos.shape[1]), dtype=np.float32)
    for i in range(3):
        out[:, i] = np.interp(dst_t, src_t, qpos[:, i])
    out[:, 3:7] = slerp_wxyz(qpos[:, 3:7], src_t, dst_t)
    for i in range(7, qpos.shape[1]):
        out[:, i] = np.interp(dst_t, src_t, qpos[:, i])
    return out


def save_qpos_npz(path: Path, qpos: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.npz")
    np.savez(temporary, qpos=np.asarray(qpos, dtype=np.float32))
    temporary.replace(path)


def write_hdmi_manifest(out_dir: Path, *, dataset_name: str, timestep: float, num_motions: int, extra: dict) -> None:
    payload = {
        "format_version": 2,
        "dataset_name": dataset_name,
        "motions_subdir": "motions",
        "timestep": float(timestep),
        "qpos_dim": QPOS_DIM,
        "num_motions": int(num_motions),
        "source": extra,
    }
    (out_dir / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
