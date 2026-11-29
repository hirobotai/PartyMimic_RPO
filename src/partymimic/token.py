"""Shared motion token: two encoders, one FSQ code (SONIC's 2 x 32).

The full-body joint reference and the teleop reference (left wrist, right wrist, head, plus the lower body) each
go through their own MLP. One of the two outputs is quantized; the decoder and the critic see only that 64-d code.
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
    """``mode`` is 0 for the joint encoder and 1 for the teleop encoder, one value per row."""

    def __init__(self, joint_dim: int, tele_dim: int, hidden):
        super().__init__()
        self.joint = mlp(joint_dim, list(hidden), TOKEN_DIM)
        self.tele = mlp(tele_dim, list(hidden), TOKEN_DIM)
        self.joint_norm = RunningNorm(joint_dim)
        self.tele_norm = RunningNorm(tele_dim)

    def forward(self, joint_goal: torch.Tensor, tele_goal: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
        zj = run_mlp(self.joint, self.joint_norm(joint_goal))
        zt = run_mlp(self.tele, self.tele_norm(tele_goal))
        m = mode.reshape(-1, 1).to(zj.dtype)
        return fsq((1.0 - m) * zj + m * zt)


def policy_reference(pi: nn.Module, motion, f: torch.Tensor, K: int, env_ids: torch.Tensor) -> torch.Tensor:
    """What ``Policy.forward`` reads as its goal: the 64-d token when the policy has a tokenizer, else the raw goal.

    Even env ids use the joint encoder, odd ids the teleop encoder (the same split as training).
    """
    if getattr(pi, "token_in", False):
        mode = (env_ids % 2).to(device=f.device, dtype=torch.float32).reshape(-1)
        return pi.tok(motion.goal_joint(f, K), motion.goal_teleop(f, K), mode)
    return motion.goal(f, K)
