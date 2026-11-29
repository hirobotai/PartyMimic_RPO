"""Fused CPU kinematics for a page of clips. The Rust library is optional; callers keep the Python path."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

_LIB = None
_TRIED = False
_BASIS = False


def _load():
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    _TRIED = True
    so = Path(__file__).resolve().parents[2] / "tools" / "rpo" / "pagekin" / "target" / "release" / "libpagekin.so"
    if not so.is_file():
        return None
    lib = ctypes.CDLL(str(so))
    lib.page_kin_set_basis.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    lib.page_kin_set_basis.restype = ctypes.c_int
    lib.page_kin_batch.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.page_kin_batch.restype = ctypes.c_int
    lib.page_kin_pread_batch.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.page_kin_pread_batch.restype = ctypes.c_int
    _LIB = lib
    return lib


class _Clip(ctypes.Structure):
    _fields_ = [
        ("q_frame", ctypes.c_int64),
        ("s_frame", ctypes.c_int64),
        ("n", ctypes.c_int),
        ("joints", ctypes.c_int),
    ]


class _In(ctypes.Structure):
    _fields_ = [
        ("qpos", ctypes.c_void_p),
        ("n", ctypes.c_int),
        ("joints", ctypes.c_int),
        ("soma", ctypes.c_void_p),
        ("soma_q", ctypes.c_void_p),
    ]


class _Out(ctypes.Structure):
    _fields_ = [
        ("p", ctypes.c_void_p),
        ("r", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("w", ctypes.c_void_p),
        ("q", ctypes.c_void_p),
        ("qd", ctypes.c_void_p),
        ("vl", ctypes.c_void_p),
        ("wl", ctypes.c_void_p),
        ("gz", ctypes.c_void_p),
        ("soma", ctypes.c_void_p),
        ("sr", ctypes.c_void_p),
    ]


def available() -> bool:
    return _load() is not None


def set_basis(rx: np.ndarray, rb: np.ndarray) -> None:
    """3x3 float64 matrices, row-major. First call wins (the library stores one basis)."""
    global _BASIS
    lib = _load()
    if lib is None or _BASIS:
        return
    rx = np.ascontiguousarray(rx, dtype=np.float64)
    rb = np.ascontiguousarray(rb, dtype=np.float64)
    rc = lib.page_kin_set_basis(rx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), rb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    if rc != 0:
        raise RuntimeError(f"page_kin_set_basis returned {rc}")
    _BASIS = True


def bake_batch(
    qpos: list[np.ndarray],
    soma: list[np.ndarray] | None,
    soma_q: list[np.ndarray] | None,
    workers: int = 8,
) -> list[dict]:
    """qpos rows are (p3, quat wxyz, joints). Returns the same fields as ``MotionLib._cpu_clip``."""
    lib = _load()
    if lib is None:
        raise RuntimeError("libpagekin.so is not built")
    nclip = len(qpos)
    ins = (_In * nclip)()
    outs = (_Out * nclip)()
    hold: list[dict] = []
    for i, q in enumerate(qpos):
        q = np.ascontiguousarray(q, dtype=np.float32)
        n, dim = q.shape
        joints = dim - 7
        has = soma is not None
        sp = sq = None
        if has:
            sp = np.ascontiguousarray(soma[i], dtype=np.float32)
            sq = np.ascontiguousarray(soma_q[i], dtype=np.float32)
        out = {
            "n": n,
            "p": np.empty((n, 3), np.float32),
            "R": np.empty((n, 3, 3), np.float32),
            "v": np.empty((n, 3), np.float32),
            "w": np.empty((n, 3), np.float32),
            "j": np.empty((n, joints), np.float32),
            "qd": np.empty((n, joints), np.float32),
            "vl": np.empty((n, 3), np.float32),
            "wl": np.empty((n, 3), np.float32),
            "gz": np.empty((n,), np.float32),
        }
        if has:
            out["soma"] = np.empty((n, 26, 3), np.float32)
            out["sR"] = np.empty((n, 3, 3), np.float32)
        hold.append({"q": q, "sp": sp, "sq": sq, "out": out})
        ins[i] = _In(q.ctypes.data, n, joints, 0 if sp is None else sp.ctypes.data, 0 if sq is None else sq.ctypes.data)
        o = out
        outs[i] = _Out(
            o["p"].ctypes.data, o["R"].ctypes.data, o["v"].ctypes.data, o["w"].ctypes.data,
            o["j"].ctypes.data, o["qd"].ctypes.data, o["vl"].ctypes.data, o["wl"].ctypes.data, o["gz"].ctypes.data,
            0 if not has else o["soma"].ctypes.data, 0 if not has else o["sR"].ctypes.data,
        )
    rc = lib.page_kin_batch(nclip, ctypes.cast(ins, ctypes.c_void_p), ctypes.cast(outs, ctypes.c_void_p), int(workers))
    if rc != 0:
        raise RuntimeError(f"page_kin_batch returned {rc}")
    return [h["out"] for h in hold]


def bake_pread(
    qfd: int,
    sfd: int,
    ufd: int,
    q_base: int,
    s_base: int,
    u_base: int,
    q_frames: list[int],
    s_frames: list[int],
    lengths: list[int],
    joints: int,
    workers: int = 8,
    soma: bool = True,
    qpos: bool = True,
) -> list[dict]:
    """Read clip frames straight from the npy files and bake them. ``sfd < 0`` skips the human root."""
    lib = _load()
    if lib is None:
        raise RuntimeError("libpagekin.so is not built")
    nclip = len(q_frames)
    clips = (_Clip * nclip)()
    outs = (_Out * nclip)()
    hold = []
    for i, (qf, sf, n) in enumerate(zip(q_frames, s_frames, lengths)):
        clips[i] = _Clip(int(qf), int(sf), int(n), int(joints))
        out = {"n": int(n)}
        if qpos:
            out.update(
                p=np.empty((n, 3), np.float32),
                R=np.empty((n, 3, 3), np.float32),
                v=np.empty((n, 3), np.float32),
                w=np.empty((n, 3), np.float32),
                j=np.empty((n, joints), np.float32),
                qd=np.empty((n, joints), np.float32),
                vl=np.empty((n, 3), np.float32),
                wl=np.empty((n, 3), np.float32),
                gz=np.empty((n,), np.float32),
            )
        if soma:
            out["soma"] = np.empty((n, 26, 3), np.float32)
            out["sR"] = np.empty((n, 3, 3), np.float32)
        hold.append(out)

        def _ptr(key: str) -> int:
            return 0 if key not in out else out[key].ctypes.data

        outs[i] = _Out(
            _ptr("p"), _ptr("R"), _ptr("v"), _ptr("w"), _ptr("j"), _ptr("qd"),
            _ptr("vl"), _ptr("wl"), _ptr("gz"), _ptr("soma"), _ptr("sR"),
        )
    rc = lib.page_kin_pread_batch(
        nclip,
        int(qfd if qpos else -1),
        int(sfd if soma else -1),
        int(ufd if soma else -1),
        int(q_base),
        int(s_base),
        int(u_base),
        ctypes.cast(clips, ctypes.c_void_p),
        ctypes.cast(outs, ctypes.c_void_p),
        int(workers),
    )
    if rc != 0:
        raise RuntimeError(f"page_kin_pread_batch returned {rc}")
    return hold
