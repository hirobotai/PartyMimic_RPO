"""Shared motion token: SONIC's encoders, one FSQ code (2 x 32).

The joint encoder, the teleop encoder, and (when the 26-point pack is loaded) the human encoder each go through
their own MLP. One of the outputs is quantized. The decoder and the critic see only that 64-d code.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .networks import RunningNorm, mlp, run_mlp

TOKEN_GROUPS = 2
FSQ_LEVELS = 32
TOKEN_DIM = TOKEN_GROUPS * FSQ_LEVELS  # 64


def fsq(z: torch.Tensor) -> torch.Tensor:
    """Straight-through quantizer: tanh into the FSQ half-range, round, gradients pass through the round."""
    half = (FSQ_LEVELS - 1) / 2
    x = z.reshape(-1, TOKEN_GROUPS, FSQ_LEVELS).tanh() * half
    q = x.round().clamp(-half, half)
    y = x + (q - x).detach()
    return (y / half).reshape(z.shape[0], TOKEN_DIM)


class MotionTokenizer(nn.Module):
    """``mode`` is 0 joint, 1 teleop, 2 human, one value per row."""

    def __init__(self, joint_dim: int, tele_dim: int, hidden, human_dim: int = 0):
        super().__init__()
        self.joint = mlp(joint_dim, list(hidden), TOKEN_DIM)
        self.tele = mlp(tele_dim, list(hidden), TOKEN_DIM)
        self.joint_norm = RunningNorm(joint_dim)
        self.tele_norm = RunningNorm(tele_dim)
        self.human = mlp(human_dim, list(hidden), TOKEN_DIM) if human_dim else None
        self.human_norm = RunningNorm(human_dim) if human_dim else None

    def forward(self, joint_goal: torch.Tensor, tele_goal: torch.Tensor, mode: torch.Tensor,
                human_goal: torch.Tensor | None = None) -> torch.Tensor:
        zj = run_mlp(self.joint, self.joint_norm(joint_goal))
        zt = run_mlp(self.tele, self.tele_norm(tele_goal))
        m = mode.reshape(-1, 1)
        z = (m == 0).to(zj.dtype) * zj + (m == 1).to(zj.dtype) * zt
        if self.human is not None:
            zh = run_mlp(self.human, self.human_norm(human_goal))
            z = z + (m == 2).to(zj.dtype) * zh
        return fsq(z)


def policy_reference(pi: nn.Module, motion, f: torch.Tensor, K: int, env_ids: torch.Tensor) -> torch.Tensor:
    """What ``Policy.forward`` reads as its goal: the 64-d token when the policy has a tokenizer, else the raw goal.

    Env id modulo the number of encoders selects joint, teleop, or human, the same split as training.
    """
    if getattr(pi, "token_in", False):
        n = 3 if getattr(motion, "has_human", False) and pi.tok.human is not None else 2
        mode = (env_ids % n).to(device=f.device, dtype=torch.float32).reshape(-1)
        joint, tele, human = motion.token_goals(f, K)
        return pi.tok(joint, tele, mode, human if n == 3 else None)
    return motion.goal(f, K)
