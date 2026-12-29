"""Feasible starts on a robot with self-collisions.

At a clip's first frame, adjust close legs before writing the state to the simulator. A few
Gauss-Newton steps on the robot's fitted leg-gap network seek the smallest joint change that
restores the gap. The reference, reward and simulator collision geometry are unchanged.
"""
import torch

from .robot import JOINT_NAMES
from .self_collision import LegGapNet, _load_gap_net


class LegSeparator:
    def __init__(self, kin, device, gap=0.01, steps=12, path=None):
        ck = _load_gap_net("leg_gap_net.pt", path)
        self.net = LegGapNet().to(device)
        self.net.load_state_dict(ck["state"])
        self.net.requires_grad_(False)
        self.leg = torch.tensor([i for i, n in enumerate(JOINT_NAMES) if any(k in n for k in ("hip", "knee", "ankle"))], device=device)
        self.lo, self.hi = kin.q_lo[self.leg], kin.q_hi[self.leg]
        self.gap, self.steps = float(gap), steps

    @torch.no_grad()
    def __call__(self, q):
        """q (n, NUM_J) -> q with the legs at least `gap` apart, and the mask of rows that were moved."""
        x = q[:, self.leg].float().clone()
        g0, _ = self.net.value_and_grad(x)
        moved = g0 < self.gap
        if not bool(moved.any()):
            return q, moved
        y = x[moved]
        for _ in range(self.steps):
            g, dg = self.net.value_and_grad(y)
            need = (self.gap + 0.002 - g).clamp_min(0.)
            y = torch.minimum(torch.maximum(y + (need / dg.pow(2).sum(-1).clamp_min(1e-6)).unsqueeze(-1) * dg, self.lo), self.hi)
        out = q.clone()
        idx = moved.nonzero().flatten()
        out[idx[:, None], self.leg[None, :]] = y.to(out.dtype)
        return out, moved


def install(env, kin, gap=0.01, path=None):
    """Install the selected robot’s separation model for indexed and masked resets."""
    sep = LegSeparator(kin, env.device, gap, path=path)
    env.start_separator = sep
    print(f"start states: legs closer than {100 * gap:g} cm at a reset are moved apart (smallest joint change)", flush=True)
    return sep
