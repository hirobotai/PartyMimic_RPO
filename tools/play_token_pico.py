"""Replay HDMI/SMPL clips through a token ONNX actor (human encoder in, robot joints out).

The live headset path is not required. A packed HDMI clip supplies the 26-point human
(``ref_soma``); the ONNX decoder outputs RPO joints. ``tools/render.py --ghost human`` draws
a person, not a second robot.

  CUDA_VISIBLE_DEVICES=0 python tools/play_token_pico.py \
      --onnx logs/<run>/rpo_human.onnx --ckpt logs/<run>/ckpt_002000.pt \
      --motion /path/to/hdmi/motions/clip.npz --out logs/<run>/pico_sim
  MUJOCO_GL=egl python tools/render.py logs/<run>/pico_sim/pico_traj.npz logs/<run>/pico_sim/pico.mp4 \
      --robot rpo --ghost human --drive policy
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import torch

from partymimic.dr import XiLayout
from partymimic.env import TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MAX_STEP_REWARD, MDP, obs_dim
from partymimic.motion import SONIC_SKIP, MotionLib, load_hdmi
from partymimic.networks import Policy, policy_kwargs, token_dims_from_state
import partymimic.networks as networks
from partymimic.robot import get_robot
from partymimic.rotations import mat_to_6d, mat_to_quat, mm3, mv3
from partymimic.token import TOKEN_DIM


MODES = {"joint": 0, "teleop": 1, "human": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--ckpt", required=True, help="tokenizer weights (encoders are not in the ONNX graph)")
    ap.add_argument("--motion", nargs="+", required=True, help="one or more HDMI npz under the packed soma_uniform tree")
    ap.add_argument("--robot", default="rpo")
    ap.add_argument("--mode", choices=("auto",) + tuple(MODES), default="auto",
                    help="auto: human encoder if the ckpt has one, else joint. human = 26-point SMPL/SOMA")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="logs/pico_sim")
    ap.add_argument("--seconds", type=float, default=0.0, help="cap rollout; 0 = whole clip")
    ap.add_argument("--mem_frac", type=float, default=0.28, help="cap this process on GPU0 (training keeps the rest)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(a.mem_frac, torch.device(a.device).index or 0)

    ck = torch.load(a.ckpt, map_location="cpu")
    a_ = ck["args"]
    if not a_.get("token"):
        raise SystemExit(f"{a.ckpt} is not a token policy")
    K, Hh = int(a_["goal_frames"]), int(a_["hist"])
    dims = token_dims_from_state(ck["pi"])
    if a.mode == "auto":
        a.mode = "human" if "human_dim" in dims else "joint"
    mode_i = MODES[a.mode]

    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    ins = {i.name for i in sess.get_inputs()}
    if ins != {"obs_history", "motion_token"}:
        raise SystemExit(f"{a.onnx} is not a token actor (inputs {sorted(ins)}); export with tools/export_onnx.py")

    robot = get_robot(a.robot)
    J = robot.num_joints
    dev = a.device
    kin = Kinematics(robot, dev)
    motion = MotionLib(list(a.motion), kin, dev, load_hdmi)
    motion.set_interface(a_.get("interface", "joint"), robot.tracked_bodies, a_.get("obs_err") or "none",
                         robot.joint_names)
    if not motion.has_human:
        raise SystemExit("a clip has no .pm_soma.npy binding; Pico replay needs the packed HDMI tree")

    networks.AMP_DTYPE = None
    widths = lambda key: tuple(int(x) for x in a_.get(key, "2048,1024,512,256").split(","))  # noqa: E731
    kw = policy_kwargs(a_, robot)
    kw.update(dims)
    pi = Policy(obs_dim(J), K * (15 + 2 * J), J, hist=Hh, enc_hidden=widths("enc_hidden"),
                dec_hidden=widths("dec_hidden"), **kw)
    missing, unexpected = pi.load_state_dict(ck["pi"], strict=False)
    if unexpected:
        raise SystemExit(f"unexpected tokenizer keys: {unexpected[:8]}")
    if a.mode == "human" and (pi.tok.human is None or any(k.startswith("tok.human") for k in missing)):
        raise SystemExit(f"{a.ckpt} has no human encoder; export a run trained with the 26-point soma pack")
    pi.to(dev).eval()

    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim,
              robot.sensing)
    C = len(motion.names)
    caps = []
    for i in range(C):
        cap = int(motion.clip_len[i].item()) - 1
        if a.seconds > 0:
            cap = min(cap, int(round(a.seconds / 0.02)))
        caps.append(max(cap, 1))
    Tmax = max(caps)
    env = TrackingSim(make_sim(robot), C, robot, motion, mdp, dev, eval_mode=True)
    ids = torch.arange(C, device=dev)
    mode = torch.full((C,), float(mode_i), device=dev)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    env.reset(ids, motion.clip_start.clone())
    root_p = np.zeros((Tmax, C, 3), np.float32)
    root_quat = np.zeros((Tmax, C, 4), np.float32)
    q = np.zeros((Tmax, C, J), np.float32)
    f_all = np.zeros((Tmax, C), np.int64)
    alive = np.zeros((Tmax, C), np.bool_)
    ret = np.zeros(C, np.float64)
    print(f"pico sim: mode={a.mode} clips={C} {motion.names} steps={caps} gpu={dev}", flush=True)

    with torch.no_grad():
        hist = None
        for t in range(Tmax):
            S = env.state()
            o = env.observe()
            hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            joint, tele, human = _token_inputs(pi, motion, env.f, K, dims)
            z = pi.tok(joint, tele, mode, human if mode_i == 2 else None)
            z_np, h_np = z.cpu().numpy(), hist.cpu().numpy()
            act = np.concatenate(
                [sess.run(None, {"obs_history": h_np[b : b + 1], "motion_token": z_np[b : b + 1]})[0] for b in range(C)],
                0,
            )
            root_p[t] = S[0].cpu().numpy()
            root_quat[t] = mat_to_quat(S[1]).cpu().numpy()
            q[t] = S[4].cpu().numpy()
            f_all[t] = env.f.cpu().numpy()
            still = ~env.done_eval.cpu().numpy()
            alive[t] = still
            out = env.step(torch.from_numpy(act).to(dev))
            ret += np.where(still, out["r"].cpu().numpy(), 0.0)
            env.f = torch.minimum(env.f, motion.clip_end - 1)
    failed = env.failed_eval.cpu().numpy().astype(bool).tolist()
    norms = [ret[i] / (caps[i] * MAX_STEP_REWARD) for i in range(C)]
    for i, name in enumerate(motion.names):
        print(f"  {name}: steps={caps[i]} failed={failed[i]} norm={norms[i]:.3f}", flush=True)

    rec = os.path.join(a.out, "pico_traj.npz")
    np.savez_compressed(
        rec,
        names=np.array(motion.names),
        root_p=root_p, root_quat=root_quat, q=q, f=f_all, alive=alive,
        ref_root_p=motion.root_p.cpu().numpy(),
        ref_root_R=motion.root_R.cpu().numpy(),
        ref_q=motion.q.cpu().numpy(),
        ref_soma=_soma_clip(motion),
        clip_start=motion.clip_start.cpu().numpy(),
        clip_len=motion.clip_len.cpu().numpy(),
    )
    meta = {
        "onnx": os.path.abspath(a.onnx),
        "ckpt": os.path.abspath(a.ckpt),
        "ckpt_iteration": int(ck.get("iteration") or 0),
        "motion": list(a.motion),
        "mode": a.mode,
        "steps": caps,
        "failed": failed,
        "norm_return": [round(x, 4) for x in norms],
        "token_dim": TOKEN_DIM,
    }
    json.dump(meta, open(os.path.join(a.out, "pico_sim.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2), flush=True)
    print(f"wrote {rec}", flush=True)

    del env
    if a.device.startswith("cuda"):
        torch.cuda.empty_cache()
        print(f"gpu0 after sim: {torch.cuda.memory_allocated()/1e6:.0f} MB allocated, "
              f"{torch.cuda.max_memory_allocated()/1e6:.0f} MB peak", flush=True)


def _soma_clip(motion) -> np.ndarray:
    """Packed hips-relative Z-up 26 points for every frame of this (usually one-clip) library."""
    if not getattr(motion, "has_human", False):
        raise SystemExit("this clip has no .pm_soma.npy; Pico replay needs the packed HDMI soma tree")
    f = torch.arange(int(motion.num_frames), device=motion.device)
    rows = motion._soma_rows(f).detach().cpu().numpy()
    return np.array(motion._soma[rows], dtype=np.float32)


def _legacy_joint(motion, f: torch.Tensor, K: int) -> torch.Tensor:
    """Old HDMI tokenizer: per 0.1 s frame, q, unscaled qd, root dp/6D/v/w (61 dims)."""
    fut = motion.sonic_frames(f, K, SONIC_SKIP)
    R0 = motion.root_R[f].transpose(-1, -2)
    dp = mv3(R0.unsqueeze(1), motion.root_p[fut] - motion.root_p[f][:, None, :])
    ori = mat_to_6d(mm3(R0.unsqueeze(1), motion.root_R[fut]))
    return torch.cat((motion.q[fut], motion.qd[fut], dp, ori, motion.root_v_local[fut], motion.root_w_local[fut]), -1).reshape(
        f.shape[0], -1
    )


def _token_inputs(pi, motion, f: torch.Tensor, K: int, dims: dict):
    joint, tele, human = motion.token_goals(f, K)
    want_j, want_t = dims.get("joint_dim"), dims.get("tele_dim")
    if want_j is not None and joint.shape[-1] != want_j:
        joint = _legacy_joint(motion, f, K)
        if joint.shape[-1] != want_j:
            raise SystemExit(f"joint token dim {joint.shape[-1]} vs ckpt {want_j}")
    if want_t is not None and tele.shape[-1] != want_t:
        tele = torch.zeros(f.shape[0], want_t, device=f.device, dtype=joint.dtype)
    if human is None and pi.tok.human is not None:
        human = torch.zeros(f.shape[0], dims["human_dim"], device=f.device, dtype=joint.dtype)
    return joint, tele, human


if __name__ == "__main__":
    sys.exit(main())
