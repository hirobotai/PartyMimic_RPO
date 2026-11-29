"""Nested wall-clock probes for one training iteration.

``PM_PROFILE=1`` turns them on. ``PM_PROFILE_SYNC=1`` (default when profiling) synchronizes the
named CUDA device at each span boundary so CPU time includes that device's work. Nested names
are ``parent.child``; parent time includes children.
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext

ENABLED = os.environ.get("PM_PROFILE") == "1"
SYNC = os.environ.get("PM_PROFILE_SYNC", "1" if ENABLED else "0") == "1"

_lock = threading.Lock()
_local = threading.local()
_cpu: dict[str, list] = defaultdict(lambda: [0.0, 0])
_log: list[str] = []


def _path(name: str) -> str:
    stack = getattr(_local, "stack", None)
    return name if not stack else f"{stack[-1]}.{name}"


@contextmanager
def span(name: str, device=None):
    """``device`` is a torch device or ``'cuda:0'`` / ``'cuda:1'``. CPU-only work omits it."""
    if not ENABLED:
        yield
        return
    import torch

    full = _path(name)
    stack = getattr(_local, "stack", None)
    if stack is None:
        _local.stack = stack = []
    stack.append(full)
    if SYNC and device is not None:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if SYNC and device is not None:
            torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t0) * 1000.0
        with _lock:
            rec = _cpu[full]
            rec[0] += dt
            rec[1] += 1
        stack.pop()


def maybe(name: str, device=None):
    return span(name, device) if ENABLED else nullcontext()


def dump(it: int, extra: str = "") -> str:
    if not ENABLED:
        return ""
    with _lock:
        acc = {k: (v[0], v[1]) for k, v in _cpu.items()}
        _cpu.clear()
    names = sorted(acc, key=lambda n: (-acc[n][0], n))
    head = f"profile it {it}"
    if extra:
        head += f": {extra}"
    lines = [head]
    for n in names:
        ms, cnt = acc[n]
        lines.append(f"  {n}: {ms:.0f} ms  x{cnt}")
    text = "\n".join(lines)
    print(text, flush=True)
    _log.append(text)
    return text


def save(path: str) -> None:
    if _log:
        open(path, "w").write("\n".join(_log) + "\n")
