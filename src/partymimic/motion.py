"""Reference motion library: retargeted clips resampled to 50 Hz, with FK of tracked bodies."""

from __future__ import annotations

import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from . import probe, terrain
from .kinematics import Kinematics
from .robot import MotionArrays, RobotSpec
from . import pagekin
from .rotations import mat_to_6d, mat_to_quat, mm3, mv3, quat_slerp, quat_to_mat, so3_log, yaw_mat

CONTROL_DT = 0.02
# SONIC release time grids at 50 Hz. Robot encoders step 0.1 s and include the current frame
# (t, t+5, ...). The SMPL encoder steps 0.02 s (t .. t+9).
SONIC_SKIP = 5
SMPL_SKIP = 1
LEG_DOF = 12  # both legs, no waist: SONIC's command_multi_future_lower_body
HUMAN_JOINTS = 26  # NOVA points in .pm_soma.npy, same names and order as SONIC's SOMA encoder.
# +90 deg about X, SONIC's Y-up to Z-up. Maps (x, y, z) to (x, -z, y).
_Y_UP_TO_Z = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))
# SONIC remove_bvh_base_rot. wxyz. BVH rest is the conjugate of SMPL's (0.5,0.5,0.5,0.5), so the
# multiply is by the SMPL base itself. remove_smpl_base_rot is the other direction and does not belong here.
_BVH_BASE_WXYZ = (0.5, 0.5, 0.5, 0.5)
# SONIC joint_pos_multi_future_wrist_*: Isaac order 23..28.
_SONIC_WRIST = (
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
)
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling
LAZY_FK_FRAMES = 20_000_000  # above this many frames the tracked-body states are not stored (PM_LAZY_FK=0/1 forces)
PAGE_FILES = 4096  # more clips than this: GPU cache + sample the full file list (PM_MOTION_PAGE=0/1 forces)


def _host_mem_gb(available: bool = False) -> float:
    if available:
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / (1024 * 1024)
        except OSError:
            pass
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1 << 30)
    except (ValueError, OSError):
        return 0.0


def _page_threads() -> int:
    env = os.environ.get("PM_PAGE_THREADS")
    if env:
        return int(env)
    nproc = os.cpu_count() or 8
    ram = _host_mem_gb()
    return 8 if ram < 24 else max(8, min(16, nproc // 4))


GOAL_Q_OFFSET = 15  # index of the joint positions q(f+1) in the goal vector (first future frame: dp 3, rot 6, v 3, w 3, then q)

# --interface: what the policy is told about the reference. "joint": root motion + joint positions / velocities per goal
# frame (GOAL_Q_OFFSET layout). "sparse5": poses of five keypoints per goal frame in the reference's own current pelvis
# heading frame, pelvis position + 6D (9), head 6D (6), then left wrist, right wrist, left ankle, right ankle position
# + 6D (9 each); no joint or velocity channel.
INTERFACES = ("joint", "sparse5")
SPARSE5_FRAME = 9 + 6 + 4 * 9
# sparse5 observation block (mdp.MDP.kp_err): wrist / ankle position (4 x 3) and orientation (4 x 3, so3_log) errors and
# the head orientation error (3) of the robot against reference frame f, both relative to their own pelvis heading frame
SPARSE5_ERR = 4 * 3 + 4 * 3 + 3
# --obs_err (joint interface only): "kp" adds sparse5's keypoint-error block for the decoder
OBS_ERRS = ("none", "kp")


def distal_arm_links(tracked: tuple[str, ...] | list[str]) -> tuple[str, str]:
    """Left / right arm-end bodies used as 'wrists': wrist_* if present, else RPO elbow_yaw, else elbow."""
    out: list[str] = []
    for side in ("left", "right"):
        for key in ("_wrist_", "_elbow_yaw_link", "_elbow_link"):
            hits = [n for n in tracked if n.startswith(side) and key in n]
            if hits:
                out.append(hits[-1])
                break
        else:
            raise KeyError(f"no distal arm link for {side} in {tuple(tracked)}")
    return out[0], out[1]


def leg_indices(joint_names: tuple[str, ...] | list[str]) -> list[int]:
    """12 leg joints in SONIC's MuJoCo order: hip pitch, roll, yaw, knee, ankle pitch, ankle roll, left then right.

    RPO calls the hip 'thigh'. Waist and torso are not part of this set."""
    keys = (
        ("hip_pitch", "thigh_pitch"),
        ("hip_roll", "thigh_roll"),
        ("hip_yaw", "thigh_yaw"),
        ("knee_joint",),
        ("ankle_pitch",),
        ("ankle_roll",),
    )
    out = []
    for side in ("left", "right"):
        for opts in keys:
            hits = [i for i, n in enumerate(joint_names) if n.startswith(side + "_") and any(k in n for k in opts)]
            if len(hits) != 1:
                raise KeyError(f"{side} {opts}: {hits}")
            out.append(hits[0])
    return out


def point_offsets(link_names: tuple[str, ...]) -> tuple[tuple[float, float, float], ...]:
    """Body-frame offsets of the 3 teleop points. G1 uses SONIC's wrist and torso numbers. RPO's arm end is
    elbow_yaw, so those links use the measured end-cap and the torso top instead of G1's 0.18 m / 0.35 m."""
    wrist = any("wrist" in n for n in link_names)
    rows = []
    for n in link_names:
        if "wrist" in n and n.startswith("left"):
            rows.append((0.18, -0.025, 0.0))
        elif "wrist" in n:
            rows.append((0.18, 0.025, 0.0))
        elif "elbow_yaw" in n:
            rows.append((0.137693, 0.0, 0.0))
        elif wrist:
            rows.append((0.0, 0.0, 0.35))
        else:
            rows.append((0.0, 0.0, 0.341676))
    return tuple(rows)


def human_joint_indices(joint_names: tuple[str, ...] | list[str]) -> list[int]:
    """Joint positions concatenated on the human encoder's 0.02 s grid, after the points and the root 6D.

    SONIC's slot is the six wrist joints. A robot without those joints uses elbow pitch and yaw, which are
    the last arm joints it has. The count is 6 or 4, not a renamed copy of the missing wrists.
    """
    names = list(joint_names)
    if all(n in names for n in _SONIC_WRIST):
        return [names.index(n) for n in _SONIC_WRIST]
    elbow = (
        "left_elbow_pitch_joint",
        "right_elbow_pitch_joint",
        "left_elbow_yaw_joint",
        "right_elbow_yaw_joint",
    )
    if all(n in names for n in elbow):
        return [names.index(n) for n in elbow]
    return []


def sparse5_bodies(tracked: tuple[str, ...]) -> list[int]:
    """Tracked-body indices of pelvis, head, left / right wrist (or arm end), left / right ankle. Neither robot has a
    head link: the head is rigid on the torso (G1 torso_link, RP1 waist_yaw_link, whose mesh carries the head). RPO has
    no wrist joint: the last arm body is elbow_yaw_link."""
    head = next(n for n in ("waist_yaw_link", "torso_link") if n in tracked)
    lw, rw = distal_arm_links(tracked)
    names = [tracked[0], head, lw, rw, "left_ankle_roll_link", "right_ankle_roll_link"]
    return [tracked.index(n) for n in names]


class MotionLib:
    def __init__(self, files: list[str], kin: Kinematics, device: str, load_motion: Callable[[str], MotionArrays]):
        self.device = device
        self.files = list(files)
        self.names = [os.path.splitext(os.path.basename(f))[0] for f in files]
        self.load_motion = load_motion
        self.kin = kin
        self.paged = False
        page = os.environ.get("PM_MOTION_PAGE")
        if page == "1" or (page != "0" and len(files) >= PAGE_FILES):
            self._init_paged(files, load_motion, kin, device)
            return
        if len(files) >= 64 and getattr(load_motion, "__name__", "") in ("load_hdmi", "load_npz"):
            with Pool(min(8, os.cpu_count() or 8)) as pool:
                loaded = pool.map(load_motion, files, chunksize=64)
        else:
            loaded = [load_motion(f) for f in files]
        ps, qs, js = [], [], []
        lens = []
        for p, quat, j, src_fps in loaded:
            p, quat, j = (torch.tensor(x, dtype=torch.float32) for x in (p, quat, j))
            if abs(src_fps * CONTROL_DT - 1.0) < 1e-6:
                n = int(p.shape[0])
            else:
                # resample to 50 Hz
                T_src = p.shape[0]
                dur = (T_src - 1) / src_fps
                n = int(np.floor(dur / CONTROL_DT)) + 1
                t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * src_fps
                i0 = torch.clamp(t.floor().long(), max=T_src - 2)
                a = (t - i0.float()).clamp(0, 1)
                p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
                j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
                quat = quat_slerp(quat[i0], quat[i0 + 1], a)
            ps.append(p), qs.append(quat), js.append(j)
            lens.append(n)
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0).to(device)  # dtype: one clip gives an empty (float) tensor
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for p, quat, j in zip(ps, qs, js):
            R = quat_to_mat(quat)
            v = _gradient(p, CONTROL_DT)
            qd = _gradient(j, CONTROL_DT)
            # angular velocity (world) by central differences of rotations
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
            w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
            w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
            root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)
        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        self.root_p, self.root_R, self.root_v, self.root_w = cat(root_p), cat(root_R), cat(root_v), cat(root_w)
        self.q, self.qd = cat(jq), cat(jqd)
        del ps, qs, js, root_p, root_R, root_v, root_w, jq, jqd
        self.kin = kin
        lazy = os.environ.get("PM_LAZY_FK")
        # tracked-body states take 1.3 KB per frame (G1): large libraries recompute them from the root and joints
        self.lazy_fk = self.num_frames > LAZY_FK_FRAMES if lazy is None else lazy == "1"
        if self.lazy_fk:
            self.body_p, self.body_R, self.body_v, self.body_w = (_LazyBodies(self, k) for k in range(4))
        else:
            with torch.no_grad():
                bp, bR, bv, bw = [], [], [], []
                for s in range(0, self.num_frames, 65536):
                    e = min(s + 65536, self.num_frames)
                    out = kin.forward(self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e])
                    bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
                self.body_p, self.body_R, self.body_v, self.body_w = torch.cat(bp), torch.cat(bR), torch.cat(bv), torch.cat(bw)
        # per-frame static goal parts: q, qd, root velocities in the root frame
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[:, 2, 2]  # -(projected gravity z) of the reference root: g_b = R^T (0,0,-1)
        # 1 s bins
        bin_clip, bin_start = [], []
        for c in range(len(lens)):
            nb = int(np.ceil(lens[c] / BIN_FRAMES))
            for b in range(nb):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        # bins tile every clip from its first frame, so a frame's bin is the last bin starting at or before it
        fr = torch.arange(self.num_frames, device=device)
        self.frame_bin = torch.searchsorted(self.bin_start, fr, right=True) - 1
        del fr
        self._bind_soma()

    def _init_paged(self, files: list[str], load_motion: Callable[[str], MotionArrays], kin: Kinematics, device: str) -> None:
        """Keep the full clip list; put a GPU cache of clips and draw resets from that cache, which is refilled
        from the full list (``replenish``). Avoids concatenating tens of millions of frames onto the GPU."""
        self.paged = True
        self.lazy_fk = True
        lens = _clip_lengths(files)
        self.clip_len = torch.tensor(lens, dtype=torch.long, device=device)
        self.clip_start = torch.cumsum(
            torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0
        ).to(device)
        self.clip_end = self.clip_start + self.clip_len - 1
        self.num_frames = int(self.clip_len.sum().item())
        self.clip_id = _SearchIndex(self.clip_start)
        p0, quat0, j0, fps0 = load_motion(files[0])
        j0 = np.asarray(j0)
        J = int(j0.shape[-1])
        self._pack, self._off, self._pack_fps = _qpos_pack(files, lens, 7 + J)
        self._dirty_slots: set[int] = set()
        pad = int(os.environ.get("PM_MOTION_PAD", "0")) or int(np.quantile(lens, 0.95))
        pad = int(max(64, min(pad, int(np.max(lens)), 2048)))
        bytes_f = (3 + 9 + 3 + 3 + J + J + 3 + 3 + 1) * 4
        budget = float(os.environ.get("PM_MOTION_CACHE_MB", "1200")) * (1 << 20)
        n_slots = int(os.environ.get("PM_MOTION_CACHE_SLOTS", "0")) or max(1024, int(budget / (pad * bytes_f)))
        n_slots = int(min(n_slots, len(files)))
        self._pad, self._n_slots = pad, n_slots
        self._slot_clip = torch.full((n_slots,), -1, dtype=torch.long, device=device)
        self._slot_tick = torch.zeros(n_slots, dtype=torch.long, device=device)
        self._clip_slot = torch.full((len(files),), -1, dtype=torch.long, device=device)
        # host copies so replenish can pick slots without a device sync per clip
        self._slot_clip_h = [-1] * n_slots
        self._slot_tick_h = [0] * n_slots
        self._clip_slot_h = [-1] * len(files)
        self._len_h = lens
        self._tick = 1
        z = lambda *s, **k: torch.zeros(*s, device=device, **k)  # noqa: E731
        self._c_root_p, self._c_root_R = z(n_slots, pad, 3), z(n_slots, pad, 3, 3)
        self._c_root_v, self._c_root_w = z(n_slots, pad, 3), z(n_slots, pad, 3)
        self._c_q, self._c_qd = z(n_slots, pad, J), z(n_slots, pad, J)
        self._c_v_local, self._c_w_local = z(n_slots, pad, 3), z(n_slots, pad, 3)
        self._c_gz = z(n_slots, pad)
        self.root_p, self.root_R = _PagedAttr(self, "_c_root_p"), _PagedAttr(self, "_c_root_R")
        self.root_v, self.root_w = _PagedAttr(self, "_c_root_v"), _PagedAttr(self, "_c_root_w")
        self.q, self.qd = _PagedAttr(self, "_c_q"), _PagedAttr(self, "_c_qd")
        self.root_v_local, self.root_w_local = _PagedAttr(self, "_c_v_local"), _PagedAttr(self, "_c_w_local")
        self.root_gz = _PagedAttr(self, "_c_gz")
        self.body_p, self.body_R, self.body_v, self.body_w = (_LazyBodies(self, k) for k in range(4))
        bin_clip, bin_start = [], []
        cs = self.clip_start.tolist()
        for c, n in enumerate(lens):
            nb = int(np.ceil(n / BIN_FRAMES))
            for b in range(nb):
                bin_clip.append(c)
                bin_start.append(int(cs[c]) + b * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, dtype=torch.long, device=device)
        self.bin_start = torch.tensor(bin_start, dtype=torch.long, device=device)
        self.num_bins = len(bin_start)
        self.frame_bin = _SearchIndex(self.bin_start)
        g = torch.Generator()
        g.manual_seed(int(os.environ.get("PM_MOTION_SEED", "0")))
        pick = torch.randperm(len(files), generator=g)[:n_slots].tolist()
        t0 = time.time()
        step = 64
        for i in range(0, len(pick), step):
            chunk = list(enumerate(pick[i : i + step], i))
            baked = self._bake_clips([c for _, c in chunk], soma=False)
            if baked is None:
                for slot, cid in chunk:
                    self._page_in(cid, slot)
            else:
                for (slot, cid), cpu in zip(chunk, baked):
                    self._commit_cpu(slot, cid, cpu)
            done = min(i + step, len(pick))
            if done % 256 == 0 or done == len(pick):
                print(f"motion cache: filled {done}/{n_slots} in {time.time() - t0:.0f}s", flush=True)
        self._dirty_slots.clear()  # learner copy takes a full snapshot; later mirrors are dirty slots only
        print(f"motion cache: {len(files)} clips, {self.num_frames} frames, {n_slots} GPU slots x {pad} "
              f"({n_slots * pad * bytes_f / (1 << 20):.0f} MB)", flush=True)
        self._bind_soma()

    def _bind_paged_views(self) -> None:
        self.clip_id = _SearchIndex(self.clip_start)
        self.frame_bin = _SearchIndex(self.bin_start)
        self.root_p, self.root_R = _PagedAttr(self, "_c_root_p"), _PagedAttr(self, "_c_root_R")
        self.root_v, self.root_w = _PagedAttr(self, "_c_root_v"), _PagedAttr(self, "_c_root_w")
        self.q, self.qd = _PagedAttr(self, "_c_q"), _PagedAttr(self, "_c_qd")
        self.root_v_local, self.root_w_local = _PagedAttr(self, "_c_v_local"), _PagedAttr(self, "_c_w_local")
        self.root_gz = _PagedAttr(self, "_c_gz")
        self.body_p, self.body_R, self.body_v, self.body_w = (_LazyBodies(self, k) for k in range(4))
        # these views close over a library; a GPU copy must point at itself, not the library it was copied from
        if getattr(self, "kp", None) is not None:
            self.kp_p, self.kp_R = _LazyBodies(self, 0, self.kp), _LazyBodies(self, 1, self.kp)
        if getattr(self, "tele_idx", None) is not None:
            self.tele_p, self.tele_R = _LazyBodies(self, 0, self.tele_idx), _LazyBodies(self, 1, self.tele_idx)

    def _clip_of(self, f: torch.Tensor) -> torch.Tensor:
        return torch.searchsorted(self.clip_start, f.reshape(-1), right=True).sub_(1).reshape(f.shape)

    def clip_is_cached(self, c: torch.Tensor) -> torch.Tensor:
        return self._clip_slot[c] >= 0

    def _gather(self, name: str, f: torch.Tensor) -> torch.Tensor:
        buf = getattr(self, name)
        c = self._clip_of(f)
        slot = self._clip_slot[c]
        loc = (f - self.clip_start[c]).clamp(0, self._pad - 1)
        return buf[slot.reshape(-1), loc.reshape(-1)].reshape((*f.shape, *buf.shape[2:]))

    def _page_in(self, cid: int, slot: int | None = None) -> int:
        hit = self._clip_slot_h[cid] if getattr(self, "_clip_slot_h", None) is not None else int(self._clip_slot[cid])
        if hit >= 0:
            return hit
        if slot is None:
            slot = int(self._slot_tick.argmin().item())
            old = int(self._slot_clip[slot])
            if old >= 0:
                self._clip_slot[old] = -1
                if getattr(self, "_clip_slot_h", None) is not None:
                    self._clip_slot_h[old] = -1
        self._commit_cpu(slot, cid, self._cpu_clip(cid))
        return slot

    def _open_kin(self) -> None:
        """File descriptors for the packed qpos and, once bound, the human arrays. pread is thread-safe on these."""
        import numpy.lib.format as fmt

        def _base(path: str) -> int:
            with open(path, "rb") as f:
                fmt.read_magic(f)
                fmt.read_array_header_1_0(f)
                return f.tell()

        if getattr(self, "_kin_fd", None) is None:
            qpath = str(self._pack.filename)
            self._kin_fd = [os.open(qpath, os.O_RDONLY), -1, -1, _base(qpath), 0, 0]
        if self._kin_fd[1] < 0 and getattr(self, "_soma", None) is not None:
            sp, sq = str(self._soma.filename), str(self._soma_quat.filename)
            self._kin_fd[1] = os.open(sp, os.O_RDONLY)
            self._kin_fd[2] = os.open(sq, os.O_RDONLY)
            self._kin_fd[4] = _base(sp)
            self._kin_fd[5] = _base(sq)

    def _bake_clips(self, cids: list[int], qpos: bool = True, soma: bool = False):
        """Fused read plus kinematics for many clips. None when the Rust library or the pack is absent."""
        pack = getattr(self, "_pack", None)
        if not cids or not pagekin.available() or pack is None or not hasattr(pack, "filename"):
            return None
        if soma and getattr(self, "_soma", None) is None:
            return None
        self._open_kin()
        if soma:
            self._ensure_human_basis()
            pagekin.set_basis(self._human_rx_np, self._human_rb_np)
        q_frames, s_frames, lens = [], [], []
        pad = self._pad
        joints = int(self._c_q.shape[-1])
        for cid in cids:
            a, b = int(self._off[cid]), int(self._off[cid + 1])
            n = min(b - a, pad)
            if soma:
                sf = int(self._soma_off_h[cid])
                if cid + 1 < len(self._soma_off_h):
                    sn = int(self._soma_off_h[cid + 1]) - sf
                    if 0 <= sn < n:
                        raise RuntimeError(f"soma clip {cid} has {sn} frames, qpos cache wants {n}")
            else:
                sf = 0
            q_frames.append(a)
            s_frames.append(sf)
            lens.append(n)
        workers = _page_threads()
        fdq, fds, fdu, qb, sb, ub = self._kin_fd
        raw = pagekin.bake_pread(
            fdq, fds, fdu, qb, sb, ub, q_frames, s_frames, lens, joints,
            workers=workers, soma=soma, qpos=qpos,
        )
        baked = []
        for row in raw:
            cpu = {"n": row["n"]}
            for k, v in row.items():
                if k != "n":
                    cpu[k] = torch.from_numpy(v)
            baked.append(cpu)
        return baked

    def _cpu_clip(self, cid: int) -> dict:
        """Kinematics of one clip on the CPU, including the baked human root when that cache exists."""
        baked = self._bake_clips([cid], soma=getattr(self, "_c_soma", None) is not None)
        if baked is not None:
            return baked[0]
        p, quat, j, src_fps = self._clip_arrays(cid)
        p, quat, j = (torch.as_tensor(x, dtype=torch.float32) for x in (p, quat, j))
        if abs(float(src_fps) * CONTROL_DT - 1.0) >= 1e-6:
            T_src = p.shape[0]
            n = int(np.floor((T_src - 1) / float(src_fps) / CONTROL_DT)) + 1
            t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * float(src_fps)
            i0 = torch.clamp(t.floor().long(), max=T_src - 2)
            a = (t - i0.float()).clamp(0, 1)
            p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
            j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
            quat = quat_slerp(quat[i0], quat[i0 + 1], a)
        n = min(int(p.shape[0]), self._pad)
        p, quat, j = p[:n], quat[:n], j[:n]
        R = quat_to_mat(quat)
        v, qd = _gradient(p, CONTROL_DT), _gradient(j, CONTROL_DT)
        w = torch.zeros_like(p)
        if n >= 3:
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
        if n >= 2:
            w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
            w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
        Rt = R.transpose(-1, -2)
        out = {
            "n": n, "p": p, "R": R, "v": v, "w": w, "j": j, "qd": qd,
            "vl": (Rt @ v.unsqueeze(-1)).squeeze(-1), "wl": (Rt @ w.unsqueeze(-1)).squeeze(-1),
            "gz": R[:, 2, 2],
        }
        if getattr(self, "_c_soma", None) is not None:
            self._ensure_human_basis()
            a = self._soma_off_h[cid]
            pos = np.array(self._soma[a : a + n], dtype=np.float32, copy=True)
            quat_h = np.array(self._soma_quat[a : a + n], dtype=np.float32, copy=True)
            if pos.shape[0] != n:
                raise RuntimeError(f"soma clip {cid} has {pos.shape[0]} frames, qpos cache wants {n}")
            local, Rz = self._bake_human_np(pos, quat_h)
            out["soma"] = torch.from_numpy(local)
            out["sR"] = torch.from_numpy(Rz)
        return out

    def _commit_cpu(self, slot: int, cid: int, cpu: dict) -> None:
        n = cpu["n"]
        sl = slice(0, n)
        self._stage(self._c_root_p[slot, sl], cpu["p"], "rp")
        self._stage(self._c_root_R[slot, sl], cpu["R"], "R")
        self._stage(self._c_root_v[slot, sl], cpu["v"], "rv")
        self._stage(self._c_root_w[slot, sl], cpu["w"], "rw")
        self._stage(self._c_q[slot, sl], cpu["j"], "q")
        self._stage(self._c_qd[slot, sl], cpu["qd"], "qd")
        self._stage(self._c_v_local[slot, sl], cpu["vl"], "vl")
        self._stage(self._c_w_local[slot, sl], cpu["wl"], "wl")
        self._stage(self._c_gz[slot, sl], cpu["gz"], "gz")
        if "soma" in cpu:
            self._stage(self._c_soma[slot, sl], cpu["soma"], "soma")
            self._stage(self._c_soma_R[slot, sl], cpu["sR"], "sR")
        self._slot_clip[slot] = cid
        self._clip_slot[cid] = slot
        self._slot_tick[slot] = self._tick
        if getattr(self, "_slot_clip_h", None) is not None:
            self._slot_clip_h[slot] = cid
            self._clip_slot_h[cid] = slot
            self._slot_tick_h[slot] = self._tick
        self._dirty_slots.add(slot)

    def _clip_arrays(self, cid: int) -> MotionArrays:
        pack = getattr(self, "_pack", None)
        if pack is None:
            return self.load_motion(self.files[cid])
        a, b = int(self._off[cid]), int(self._off[cid + 1])
        q = np.array(pack[a:b], dtype=np.float32, copy=True)
        fps = self._pack_fps
        src_fps = float(fps[cid] if np.ndim(fps) else fps)
        return q[:, :3], q[:, 3:7], q[:, 7:], src_fps

    def replenish(self, n: int = 64, keep: torch.Tensor | None = None) -> None:
        """Replace unused GPU slots with fresh clips drawn from the full file list."""
        if not self.paged or n <= 0:
            return
        keep_ids = []
        if keep is not None and keep.numel():
            keep_ids = [int(x) for x in self._clip_of(keep).detach().unique().cpu().tolist()]
        with probe.span("page.prepare"):
            self.prepare_replenish(n, keep_ids)
        with probe.span("page.commit", self.device):
            self.commit_replenish()

    def prepare_replenish(self, n: int, keep_ids: list[int]) -> None:
        """Choose clips and build their CPU tensors. No device work, so a side thread can run it while the GPUs
        finish the iteration."""
        pinned = set(keep_ids)
        order = sorted(range(self._n_slots), key=lambda s: self._slot_tick_h[s])
        self._tick += 1
        plan = []
        n_files = len(self.files)
        for slot in order:
            if len(plan) >= n:
                break
            old = self._slot_clip_h[slot]
            if old in pinned:
                continue
            cid = int(torch.randint(n_files, (1,)).item())
            if self._clip_slot_h[cid] >= 0:
                continue
            if old >= 0:
                self._clip_slot_h[old] = -1
                self._slot_clip_h[slot] = -1
            self._slot_clip_h[slot] = cid
            self._clip_slot_h[cid] = slot
            self._slot_tick_h[slot] = self._tick
            plan.append((slot, cid, old))
        cids = [cid for _, cid, _ in plan]
        with probe.span("bake"):
            baked = self._bake_clips(cids, soma=getattr(self, "_c_soma", None) is not None)
            if baked is None:
                baked = [self._cpu_clip(cid) for cid in cids]
        self._plan = [(slot, cid, old, cpu) for (slot, cid, old), cpu in zip(plan, baked)]

    def commit_replenish(self) -> None:
        """Upload the clips ``prepare_replenish`` built. Queued on the current stream, after whatever GPU work is
        already there."""
        plan = getattr(self, "_plan", None) or []
        self._async_page = True
        self._xfer_pool()
        try:
            with probe.span("upload", self.device):
                for i, (slot, cid, old, cpu) in enumerate(plan):
                    self._swap_i = i
                    if old >= 0:
                        self._clip_slot[old] = -1
                        self._slot_clip[slot] = -1
                    self._commit_cpu(slot, cid, cpu)
        finally:
            self._async_page = False
            self._plan = None

    def mirror_cache(self, other: "MotionLib") -> None:
        if not self.paged or other is self:
            return
        with probe.span("mirror", self.device):
            self._mirror_cache(other)

    def _mirror_cache(self, other: "MotionLib") -> None:
        dirty = getattr(self, "_dirty_slots", None)
        if not dirty:
            other._tick = self._tick
            return
        for k in ("_slot_clip", "_slot_tick", "_clip_slot"):
            getattr(other, k).copy_(getattr(self, k))
        idx = torch.tensor(sorted(dirty), dtype=torch.long, device=self.device)
        self._dirty_slots.clear()
        idx_d = idx.to(other.device)
        keys = ["_c_root_p", "_c_root_R", "_c_root_v", "_c_root_w", "_c_q", "_c_qd",
                "_c_v_local", "_c_w_local", "_c_gz"]
        if getattr(self, "_c_soma", None) is not None:
            keys += ["_c_soma", "_c_soma_R"]
        for k in keys:
            src = getattr(self, k)
            getattr(other, k)[idx_d] = src[idx].to(other.device)
        other._tick = self._tick
        other._pad, other._n_slots = self._pad, self._n_slots
        other.paged = True

    def bin_features(self) -> torch.Tensor:
        """(num_bins, 5) per 1 s bin of the reference: root height mean and std, log(1 + horizontal root speed),
        |yaw rate|, log(1 + joint speed norm)."""
        if self.paged:
            raise RuntimeError("bin_features needs the resident library")
        fb, nb = self.frame_bin, self.num_bins
        cnt = torch.zeros(nb, device=self.device).index_add_(0, fb, torch.ones_like(fb, dtype=torch.float32))
        mean = lambda x: torch.zeros(nb, device=self.device).index_add_(0, fb, x) / cnt  # noqa: E731
        z = self.root_p[:, 2]
        mz = mean(z)
        sz = (mean(z * z) - mz**2).clamp(min=0).sqrt()
        sp = torch.log1p(mean(self.root_v[:, :2].norm(dim=-1)))
        return torch.stack((mz, sz, sp, mean(self.root_w[:, 2].abs()), torch.log1p(mean(self.qd.norm(dim=-1)))), -1)

    def bin_clusters(self, k: int, iters: int = 50, seed: int = 0) -> torch.Tensor:
        """k-means labels (num_bins,) of the standardized bin_features."""
        x = self.bin_features()
        x = (x - x.mean(0)) / x.std(0).clamp(min=1e-6)
        g = torch.Generator(device="cpu").manual_seed(seed)
        c = x[torch.randperm(len(x), generator=g)[:k].to(x.device)]
        for _ in range(iters):
            lab = torch.cdist(x, c).argmin(1)
            for j in range(k):
                m = lab == j
                if m.any():
                    c[j] = x[m].mean(0)
        return torch.cdist(x, c).argmin(1)

    @staticmethod
    def from_dir(path: str, robot: RobotSpec, kin: Kinematics, device: str) -> MotionLib:
        hdmi = _hdmi_motion_files(path)
        if hdmi is not None:
            return MotionLib(hdmi, kin, device, load_hdmi)
        files = sorted(glob.glob(os.path.join(path, robot.motion_glob), recursive="**" in robot.motion_glob))
        if not files:  # humanoid_s0 motion library: npz clips of world body states, pelvis first
            return MotionLib(sorted(glob.glob(os.path.join(path, "*.npz"))), kin, device, load_npz)
        return MotionLib(files, kin, device, robot.load_motion)

    def set_ref_contact(self, feet: list[int], margin: float = 0.015, vmax: float = 0.5, q: float = 0.05) -> None:
        """Speed-branch reference foot contact (num_frames, len(feet)): height below the clip's own floor (the
        q-quantile of that foot's height in the clip) + margin, and horizontal speed below vmax. A fixed 4.5 cm
        threshold misses most stance frames of clips whose retargeted feet sit ~1 cm higher (LAFAN1 subject1:
        floor ~4.5 cm against ~3.5 cm for the others)."""
        if self.paged:
            return
        z, vh = [], []
        with torch.no_grad():
            for s in range(0, self.num_frames, 65536):
                f = torch.arange(s, min(s + 65536, self.num_frames), device=self.device)
                bp, _, bv, _ = self.bodies(f)
                zf = bp[:, feet, 2]
                if self.terrain_boxes is not None:  # height above the terrain under the foot
                    zf = zf - terrain.top(self.terrain_boxes[self.clip_id[f]], bp[:, feet, 0], bp[:, feet, 1])
                z.append(zf), vh.append(bv[:, feet, :2].norm(dim=-1))
        z, vh = torch.cat(z), torch.cat(vh)
        floor = torch.zeros_like(z)
        for s, n in zip(self.clip_start.tolist(), self.clip_len.tolist()):
            floor[s : s + n] = z[s : s + n].quantile(q, dim=0)
        self.ref_contact = ((z < floor + margin) & (vh < vmax)).float()

    def bodies(self, f: torch.Tensor):
        """Tracked-body positions, rotations, linear and angular velocities of reference frames f (any shape)."""
        if self.lazy_fk:
            return self.kin.forward(self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f])
        return self.body_p[f], self.body_R[f], self.body_v[f], self.body_w[f]

    terrain_boxes: torch.Tensor | None = None  # --terrain: (num_clips, terrain.BOXES, terrain.BOX), set_terrain

    def set_terrain(self, motion_dir: str) -> int:
        """Load the clips' terrain (terrain.load) before set_ref_contact; returns the number of terrain clips."""
        self.terrain_boxes, n = terrain.load(motion_dir, self.names, self.device)
        return n

    interface = "joint"
    obs_err = "none"  # --obs_err: error block of the joint interface (mdp.obs_err_dim)
    kp: list[int] | None = None  # sparse5 / --obs_err kp: tracked-body indices of the keypoints (sparse5_bodies)

    def set_interface(self, interface: str, tracked: tuple[str, ...], obs_err: str = "none",
                      joint_names: tuple[str, ...] | None = None) -> None:
        assert interface in INTERFACES, interface
        assert obs_err in OBS_ERRS and (obs_err == "none" or interface == "joint"), (interface, obs_err)
        self.interface, self.obs_err = interface, obs_err
        names = tuple(tracked)
        self.kp = sparse5_bodies(names)
        # SONIC teleop order: left wrist, right wrist, head. RPO wrists are the arm-end links.
        lw, rw = distal_arm_links(names)
        head = next(n for n in ("waist_yaw_link", "torso_link") if n in names)
        self.tele_idx = [names.index(n) for n in (lw, rw, head)]
        lower_keys = ("thigh", "knee", "ankle", "torso", "waist")
        lower = [i for i, n in enumerate(joint_names or ()) if any(k in n for k in lower_keys)]
        self.lower_idx = torch.tensor(lower, device=self.device, dtype=torch.long)
        self.leg_idx = torch.tensor(leg_indices(joint_names or ()), device=self.device, dtype=torch.long)
        self.human_q_idx = torch.tensor(human_joint_indices(joint_names or ()), device=self.device, dtype=torch.long)
        self.tele_offset = torch.tensor(point_offsets((lw, rw, head)), device=self.device, dtype=torch.float32)
        self._ensure_human_basis()
        if self.lazy_fk:
            self.kp_p, self.kp_R = _LazyBodies(self, 0, self.kp), _LazyBodies(self, 1, self.kp)
            self.tele_p, self.tele_R = _LazyBodies(self, 0, self.tele_idx), _LazyBodies(self, 1, self.tele_idx)
        else:
            self.kp_p, self.kp_R = self.body_p[:, self.kp].contiguous(), self.body_R[:, self.kp].contiguous()
            self.tele_p, self.tele_R = self.body_p[:, self.tele_idx].contiguous(), self.body_R[:, self.tele_idx].contiguous()

    def goal_dim(self, K: int) -> int:
        if self.interface == "sparse5":
            return K * SPARSE5_FRAME
        return K * (3 + 6 + 3 + 3 + 2 * self.q.shape[-1])

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def sonic_frames(self, f: torch.Tensor, K: int, skip: int) -> torch.Tensor:
        """Frames f, f+skip, ... (K of them), clamped to the clip. Includes the current frame. Shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(K, device=f.device) * skip
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal_joint_dim(self, K: int) -> int:
        """Per SONIC frame: joint position, unscaled joint velocity, root 6D."""
        return K * (2 * self.q.shape[-1] + 6)

    def goal_tele_dim(self, K: int) -> int:
        """12 leg joints, position then velocity, over the 0.1 s grid, plus the current 3-point position and quaternion."""
        return K * 2 * len(self.leg_idx) + 3 * 3 + 3 * 4

    def goal_human_dim(self, K: int) -> int:
        """Per frame: 26 root-local points, root 6D, then the distal arm joint positions. No point velocity."""
        n = len(getattr(self, "human_q_idx", ()))
        return K * (HUMAN_JOINTS * 3 + 6 + n)

    def goal_joint(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """SONIC's G1 encoder, on this robot's joints.

        Ten frames at 0.1 s starting at the current frame. Each frame is q, qd in rad/s (not scaled), and the
        reference root orientation in the current reference root's frame (6D). SONIC's root term is relative to
        the live robot; this one is not. SONIC also reshapes the position-then-velocity concatenation so one
        slot mixes two frames. Each slot here is one frame.
        """
        fut = self.sonic_frames(f, K, SONIC_SKIP)
        R0 = self.root_R[f].transpose(-1, -2).unsqueeze(1)
        ori = mat_to_6d(mm3(R0, self.root_R[fut]))
        return torch.cat((self.q[fut], self.qd[fut], ori), -1).reshape(f.shape[0], -1)

    def goal_teleop(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """SONIC's teleop encoder, without the robot-relative root term.

        Leg joints (12, SONIC order, no waist) are position for every 0.1 s frame, then unscaled velocity the
        same way. The 3 points are the current frame only, in the reference root's full orientation, as a
        position and a quaternion. Point velocity is not included.
        """
        fut = self.sonic_frames(f, K, SONIC_SKIP)
        idx = self.leg_idx
        q = self.q[fut][..., idx].reshape(f.shape[0], -1)
        qd = self.qd[fut][..., idx].reshape(f.shape[0], -1)
        off = self.tele_offset
        p = self.tele_p[f] + mv3(self.tele_R[f], off)
        R0 = self.root_R[f].transpose(-1, -2).unsqueeze(1)
        p = mv3(R0, p - self.root_p[f][:, None, :])
        quat = mat_to_quat(mm3(R0, self.tele_R[f]))
        return torch.cat((q, qd, p.reshape(f.shape[0], -1), quat.reshape(f.shape[0], -1)), -1)

    def token_goals(self, f: torch.Tensor, K: int):
        """Joint, teleop, and (when packed) human encoder inputs.

        Joint and teleop are the compiled encoders. The human vector reads baked root-local points and only
        forms the window-relative 6D, so the quaternion conversion stays out of the training graph.
        """
        # goal_joint / goal_teleop stay compiled on their own. Fusing them into one compiled
        # function retraces the kinematics and does not finish in a normal startup.
        joint = self.goal_joint(f, K)
        tele = self.goal_teleop(f, K)
        human = self.goal_human(f, K) if self.has_human else None
        return joint, tele, human

    def goal_human(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """SONIC's SOMA encoder on the 26 NOVA points.

        Ten frames at 0.02 s from the current frame. The hips quaternion is turned Y-up to Z-up and then
        multiplied by the BVH base (SONIC ``remove_bvh_base_rot``). Each point is rotated by that frame's
        corrected root. The root 6D is relative to the current frame, so frame 0 is the identity. SONIC's root
        6D is relative to the live robot. Distal arm joint positions (6 wrists, or 4 elbow joints on RPO) are
        appended on the same grid, positions only.
        """
        if not self.has_human:
            raise RuntimeError("no .pm_soma.npy for this motion library")
        fut = self.sonic_frames(f, K, SMPL_SKIP)
        if getattr(self, "_c_soma_R", None) is not None:
            local = self._gather("_c_soma", fut)
            Rz = self._gather("_c_soma_R", fut)
        else:
            rows = self._soma_rows(fut).detach().cpu().numpy()
            pos = torch.as_tensor(np.array(self._soma[rows], dtype=np.float32), device=f.device)
            quat = torch.as_tensor(np.array(self._soma_quat[rows], dtype=np.float32), device=f.device)
            Rz = self._human_root(quat)
            local = mv3(Rz.transpose(-1, -2).unsqueeze(-3), pos)
        R0 = Rz[:, :1].transpose(-1, -2)
        ori = mat_to_6d(mm3(R0, Rz))
        q = self.q[fut][..., self.human_q_idx]
        return torch.cat((local.flatten(-2), ori, q), -1).reshape(f.shape[0], -1)

    def _human_root(self, quat: torch.Tensor) -> torch.Tensor:
        """Y-up hips quaternion to the Z-up root SONIC uses for SOMA: Rx(+90°) then the BVH base on the right."""
        Ry = quat_to_mat(quat)
        return mm3(mm3(self._human_rx.expand(Ry.shape), Ry), self._human_rb.expand(Ry.shape))

    def _soma_rows(self, f: torch.Tensor) -> torch.Tensor:
        c = self.clip_id[f]
        return self._soma_clip_off[c] + (f - self.clip_start[c])

    def _bind_soma(self) -> None:
        """Map each clip onto .pm_soma.npy when this library is a subset of the packed dataset."""
        self.has_human = False
        root = _dataset_cache_dir(self.files)
        pos_p, quat_p, off_p = root / ".pm_soma.npy", root / ".pm_soma_quat.npy", root / ".pm_qpos_off.npy"
        motions = root / "motions"
        if not (pos_p.is_file() and quat_p.is_file() and off_p.is_file() and motions.is_dir()):
            return
        off = np.load(off_p)
        full = sorted(str(p) for p in motions.rglob("*.npz"))
        if len(full) != len(off) - 1:
            return
        index = {os.path.relpath(p, motions): i for i, p in enumerate(full)}
        try:
            ids = [index[os.path.relpath(f, motions)] for f in self.files]
        except KeyError:
            return
        self._soma = np.load(pos_p, mmap_mode="r")
        self._soma_quat = np.load(quat_p, mmap_mode="r")
        self._soma_clip_off = torch.tensor(off[np.asarray(ids)], dtype=torch.long, device=self.device)
        self._soma_off_h = off[np.asarray(ids)].astype(np.int64, copy=False).tolist()
        self.has_human = True
        if self.paged:
            # local points and the corrected root, computed once per cached frame. The hot path only
            # gathers them; it does not redo the Y-up / BVH-base rotation inside the CUDA graph.
            self._c_soma = torch.zeros(self._n_slots, self._pad, HUMAN_JOINTS, 3, device=self.device)
            self._c_soma_R = torch.zeros(self._n_slots, self._pad, 3, 3, device=self.device)
            slots = [int(x) for x in self._slot_clip.detach().cpu().tolist()]
            pairs = [(slot, cid) for slot, cid in enumerate(slots) if cid >= 0]
            t0 = time.time()
            step = 64
            for i in range(0, len(pairs), step):
                chunk = pairs[i : i + step]
                baked = self._bake_clips([c for _, c in chunk], qpos=False, soma=True)
                if baked is None:
                    for slot, cid in chunk:
                        self._page_soma(cid, slot)
                else:
                    for (slot, _cid), cpu in zip(chunk, baked):
                        n = cpu["n"]
                        self._stage(self._c_soma[slot, :n], cpu["soma"], "soma")
                        self._stage(self._c_soma_R[slot, :n], cpu["sR"], "sR")
                done = min(i + step, len(pairs))
                if done % 1024 < step or done == len(pairs):
                    print(f"soma cache: filled {done}/{len(pairs)} in {time.time() - t0:.0f}s", flush=True)
            self._dirty_slots.clear()

    def _page_soma(self, cid: int, slot: int, n: int | None = None, a: int | None = None) -> None:
        if n is None:
            n = min(self._len_h[cid], self._pad)
        if a is None:
            a = self._soma_off_h[cid]
        pos = np.array(self._soma[a : a + n], dtype=np.float32, copy=True)
        quat = np.array(self._soma_quat[a : a + n], dtype=np.float32, copy=True)
        if pos.shape[0] != n:
            raise RuntimeError(f"soma clip {cid} has {pos.shape[0]} frames, qpos cache wants {n}")
        self._ensure_human_basis()
        local, Rz = self._bake_human_np(pos, quat)
        self._stage(self._c_soma[slot, :n], torch.from_numpy(local), "soma")
        self._stage(self._c_soma_R[slot, :n], torch.from_numpy(Rz), "sR")

    def _xfer_pool(self) -> None:
        """Pinned scratch for one replenish (64 clips). Reused after the iteration's device sync, so the loop does
        not call cudaHostAlloc per tensor."""
        if getattr(self, "_pool", None) is not None:
            return
        p, J = self._pad, int(self._c_q.shape[-1])
        e = lambda *s: torch.empty(*s, pin_memory=True)  # noqa: E731
        self._pool = [
            {
                "rp": e(p, 3), "R": e(p, 3, 3), "rv": e(p, 3), "rw": e(p, 3),
                "q": e(p, J), "qd": e(p, J), "vl": e(p, 3), "wl": e(p, 3), "gz": e(p),
                "soma": e(p, HUMAN_JOINTS, 3), "sR": e(p, 3, 3),
            }
            for _ in range(64)
        ]

    def _stage(self, dst: torch.Tensor, src: torch.Tensor, key: str) -> None:
        """Copy a CPU tensor into a GPU cache slot. During replenish the copy is queued, so the host does not wait
        for the device between clips."""
        src = src.detach().to(dtype=dst.dtype).contiguous()
        if not getattr(self, "_async_page", False):
            dst.copy_(src)
            return
        buf = self._pool[self._swap_i][key]
        n = src.shape[0]
        buf[:n].copy_(src)
        dst.copy_(buf[:n], non_blocking=True)

    def _bake_human_np(self, pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Root-local 26 points and the corrected root, same as ``_human_root`` then ``R.T @ points``."""
        q = quat.astype(np.float64, copy=False)
        q = q / np.linalg.norm(q, axis=-1, keepdims=True)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        Ry = np.stack(
            (
                1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
            ),
            axis=-1,
        ).reshape(-1, 3, 3)
        R = np.matmul(np.matmul(self._human_rx_np, Ry), self._human_rb_np)
        local = np.matmul(np.swapaxes(R, -1, -2)[:, None, :, :], pos.astype(np.float64, copy=False)[..., None])
        return local.squeeze(-1).astype(np.float32), R.astype(np.float32)

    def _ensure_human_basis(self) -> None:
        dev = torch.device(self.device)
        if getattr(self, "_human_rx", None) is not None and self._human_rx.device == dev:
            return
        self._human_rx = torch.tensor(_Y_UP_TO_Z, device=self.device, dtype=torch.float32)
        self._human_rb = quat_to_mat(torch.tensor(_BVH_BASE_WXYZ, device=self.device, dtype=torch.float32))
        self._human_rx_np = np.asarray(_Y_UP_TO_Z, dtype=np.float64)
        self._human_rb_np = self._human_rb.detach().float().cpu().numpy().astype(np.float64)

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Goal features from the reference only: K future frames relative to the current reference frame.

        The joint interface stays the pre-token layout (root motion, then q and qd scaled by 0.1, frames f+1..f+K).
        The SONIC token inputs are goal_joint / goal_teleop / goal_human.
        """
        if self.interface == "sparse5":
            fut = self.future_frames(f, K)
            H = yaw_mat(self.root_R[f])
            Ht = H.transpose(-1, -2).unsqueeze(1)
            Hk = Ht.unsqueeze(2)
            p = mv3(Hk, self.kp_p[fut] - self.root_p[f][:, None, None])
            r = mat_to_6d(mm3(Hk, self.kp_R[fut]))
            feats = torch.cat((p[:, :, 0], r[:, :, 0], r[:, :, 1], torch.cat((p[:, :, 2:], r[:, :, 2:]), -1).flatten(-2)), -1)
            return feats.reshape(f.shape[0], -1)
        fut = self.future_frames(f, K)
        H = yaw_mat(self.root_R[f])
        Ht = H.transpose(-1, -2).unsqueeze(1)
        dp = mv3(Ht, self.root_p[fut] - self.root_p[f].unsqueeze(1))
        rot = mat_to_6d(mm3(Ht, self.root_R[fut]))
        feats = torch.cat(
            (dp, rot, self.root_v_local[fut], self.root_w_local[fut], self.q[fut], self.qd[fut] * 0.1), -1
        )
        return feats.reshape(f.shape[0], -1)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]


class _LazyBodies:
    """body_p / body_R / body_v / body_w (k = 0..3) of a library without stored body states: indexing with frames
    computes them by forward kinematics (``bodies``); ``sel`` keeps only those tracked bodies (keypoints)."""

    def __init__(self, lib: MotionLib, k: int, sel: list[int] | None = None):
        self.lib, self.k, self.sel = lib, k, sel

    def __getitem__(self, f):
        x = self.lib.bodies(f)[self.k]
        return x if self.sel is None else x[..., self.sel, :] if self.k != 1 else x[..., self.sel, :, :]


def load_npz(path: str):
    d = np.load(path)
    if "qpos" in d.files:
        return load_hdmi(path)
    return d["body_pos_w"][:, 0], d["body_quat_w"][:, 0], d["joint_pos"], float(d["fps"].reshape(-1)[0])


def load_hdmi(path: str, fps: float = 50.0):
    """any4hdmi qpos npz: (T, 7+J) = root xyz, root quat wxyz, joints. Default 50 Hz."""
    d = np.load(path)
    q = np.asarray(d["qpos"], dtype=np.float32)
    if "fps" in d.files:
        fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    if q.ndim != 2 or q.shape[1] < 8:
        raise ValueError(f"{path}: HDMI qpos expected (T, 7+J), got {q.shape}")
    return q[:, :3], q[:, 3:7], q[:, 7:], float(fps)


def _hdmi_motion_files(path: str) -> list[str] | None:
    root = Path(path)
    manifest = root / "manifest.json"
    if manifest.is_file():
        meta = json.loads(manifest.read_text())
        if int(meta.get("format_version", 0)) == 2 and "qpos_dim" in meta:
            sub = meta.get("motions_subdir", "motions")
            files = sorted(str(p) for p in (root / sub).rglob("*.npz"))
            return files or None
    motions = root / "motions"
    search = motions if motions.is_dir() else root
    files = sorted(str(p) for p in search.rglob("*.npz"))
    if files:
        try:
            with np.load(files[0]) as z:
                if "qpos" in z.files:
                    return files
        except OSError:
            return None
    return None


class _SearchIndex:
    """clip_id[f] / frame_bin[f] without a dense (num_frames,) table."""

    def __init__(self, starts: torch.Tensor):
        self.starts = starts

    def __getitem__(self, f: torch.Tensor) -> torch.Tensor:
        return torch.searchsorted(self.starts, f.reshape(-1), right=True).sub_(1).reshape(f.shape)


class _PagedAttr:
    def __init__(self, lib: MotionLib, name: str):
        self.lib, self.name = lib, name

    def __getitem__(self, f: torch.Tensor) -> torch.Tensor:
        return self.lib._gather(self.name, f)

    @property
    def shape(self):
        buf = getattr(self.lib, self.name)
        return (self.lib.num_frames, *buf.shape[2:])

    def cpu(self):
        raise RuntimeError("paged MotionLib: materialize a clip through gather, not .cpu() on the whole library")


def _hdmi_len(path: str) -> int:
    with np.load(path) as z:
        q = z["qpos"] if "qpos" in z.files else z["joint_pos"]
        return int(np.asarray(q).shape[0])


def _dataset_cache_dir(files: list[str]) -> Path:
    root = Path(files[0]).resolve()
    for p in root.parents:
        if (p / "motions").is_dir() or (p / "manifest.json").is_file():
            return p
    return Path(files[0]).resolve().parent


def _clip_lengths(files: list[str]) -> np.ndarray:
    cache = _dataset_cache_dir(files) / ".pm_clip_len.npy"
    if cache.is_file():
        arr = np.load(cache)
        if arr.shape[0] == len(files):
            return arr
    with Pool(min(8, os.cpu_count() or 8)) as pool:
        lens = np.asarray(pool.map(_hdmi_len, files, chunksize=64), dtype=np.int32)
    np.save(cache, lens)
    return lens


def _qpos_pack(files: list[str], lens: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray, float]:
    """One packed (N, dim) qpos table for paged loads. RAM when the host has headroom, else mmap."""
    cache = _dataset_cache_dir(files)
    pack_path, off_path = cache / ".pm_qpos.npy", cache / ".pm_qpos_off.npy"
    off = np.cumsum(np.concatenate(([0], np.asarray(lens, dtype=np.int64))))
    n = int(off[-1])
    ok = (
        pack_path.is_file()
        and off_path.is_file()
        and np.array_equal(np.load(off_path), off)
    )
    if ok:
        mm = np.load(pack_path, mmap_mode="r")
        ok = mm.ndim == 2 and mm.shape == (n, dim)
        del mm
    if not ok:
        tmp = pack_path.with_suffix(".npy.tmp")
        if tmp.exists():
            tmp.unlink()
        mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, dim))
        t0 = time.time()

        def _fill(i: int) -> None:
            with np.load(files[i]) as z:
                q = np.asarray(z["qpos"] if "qpos" in z.files else z["joint_pos"], dtype=np.float32)
            if q.ndim != 2 or q.shape[1] != dim or q.shape[0] != int(lens[i]):
                raise ValueError(f"{files[i]}: packed qpos expected ({int(lens[i])}, {dim}), got {q.shape}")
            mm[int(off[i]) : int(off[i + 1])] = q

        workers = min(_page_threads(), os.cpu_count() or 8)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(_fill, range(len(files)), chunksize=64)):
                if (i + 1) % 4096 == 0 or i + 1 == len(files):
                    print(f"qpos pack: {i + 1}/{len(files)} clips, {n} frames in {time.time() - t0:.0f}s", flush=True)
        mm.flush()
        del mm
        os.replace(tmp, pack_path)
        np.save(off_path, off)
        print(f"qpos pack: wrote {pack_path} ({n * dim * 4 / (1 << 20):.0f} MB)", flush=True)
    # 6 GB qpos in RAM used to OOM a 16 GB host together with torch.compile. With ~32 GB, preload
    # when MemAvailable leaves a 10 GB headroom; PM_MOTION_PRELOAD=0/1 overrides. Soma stays mmap.
    pack_gb = pack_path.stat().st_size / (1 << 30)
    env = os.environ.get("PM_MOTION_PRELOAD")
    if env is None:
        preload = _host_mem_gb(available=True) > pack_gb + 10.0
    else:
        preload = env != "0"
    if preload:
        t0 = time.time()
        arr = np.load(pack_path)
        print(f"qpos pack: preloaded {arr.nbytes / (1 << 20):.0f} MB in {time.time() - t0:.1f}s "
              f"(PM_MOTION_PRELOAD=0 to mmap)", flush=True)
    else:
        print(f"qpos pack: mmap {pack_path}", flush=True)
        arr = np.load(pack_path, mmap_mode="r")
    return arr, off, 1.0 / CONTROL_DT


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g
