#!/usr/bin/env python3
"""Fit MimicNow's actor costs and reset separator on the original Hunter130 collision meshes."""
# ruff: noqa: E402  # Select the robot or set up the repository path before local imports.
import argparse
from itertools import combinations
import multiprocessing as mp
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mimicnow import select_robot

select_robot("hunter130")
from mimicnow.robot import JOINT_NAMES, MJCF_PATH, NUM_J
from mimicnow.self_collision import BodyGapNet, LegGapNet
from tools.fit_body_gaps import _init, _labels


def fit(net, x, y, lo, hi, steps, output, **metadata):
    net.lo.copy_(lo)
    net.span.copy_(hi - lo)
    net = net.cuda()
    x, y = x.cuda(), y.clamp(-.08, .10).cuda()
    split = len(x) - len(x) // 20
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=0.)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, .003, total_steps=steps)
    for _ in range(steps):
        rows = torch.randint(split, (4096,), device="cuda")
        target = y[rows]
        err = torch.nn.functional.smooth_l1_loss(net(x[rows]), target, beta=.005, reduction="none")
        loss = (err * (1 + 4 * (target < .06).float())).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    with torch.no_grad():
        error = (net(x[split:]) - y[split:]).abs()
        near = error[y[split:] < .06]
    print(f"{output}: near contact MAE {1000 * near.mean():.2f} mm, p99 {1000 * near.quantile(.99):.2f} mm", flush=True)
    torch.save(dict(state=net.cpu().state_dict(), robot="hunter130", joint_names=JOINT_NAMES,
                    near_contact_error_m=float(near.mean()), near_contact_p99_m=float(near.quantile(.99)),
                    **metadata), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-dir", type=Path, default=ROOT / "data/hunter130_50hz")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/hunter130_gaps")
    parser.add_argument("--samples", type=int, default=400000)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    m = mujoco.MjModel.from_xml_path(MJCF_PATH)
    adr = np.array([m.jnt_qposadr[m.joint(name).id] for name in JOINT_NAMES])
    # One collision mesh per moving link. Drop parent-child and explicitly excluded pairs.
    excluded = set(m.exclude_signature.tolist())
    pairs = [(m.body(a).name, m.body(b).name) for a, b in combinations(range(1, m.nbody), 2)
             if m.body_parentid[b] != a and (a << 16) + b not in excluded]
    leg_pairs = [i for i, (a, b) in enumerate(pairs) if a.startswith("left_") and b.startswith("right_")
                 and all(any(k in n for k in ("hip", "knee", "ankle")) for n in (a, b))]
    assert len(leg_pairs) == 36
    lo, hi = torch.tensor(m.jnt_range[1:], dtype=torch.float32).T
    states = np.load(args.motion_dir / "states.npy", mmap_mode="r")
    if states.shape[1] != 18 + 2 * NUM_J:
        raise ValueError("Expected Hunter130 motion states")
    n = args.samples
    x = torch.tensor(states[torch.randint(len(states), (n,)).numpy(), 18:18 + NUM_J])
    x += torch.randn_like(x) * torch.tensor([0., .05, .1, .2, .3])[torch.randint(5, (n, 1))]
    uniform = torch.rand(n) < .1
    x[uniform] = lo + (hi - lo) * torch.rand(int(uniform.sum()), NUM_J)
    x = x.clamp(lo, hi)
    chunks = np.array_split(x.numpy().astype(np.float64), 512)
    with mp.Pool(args.workers, initializer=_init, initargs=(pairs, MJCF_PATH)) as pool:
        distances = torch.from_numpy(np.concatenate(pool.map(_labels, [(c, adr) for c in chunks])))
    print(f"Labeled {n} poses, {len(pairs)} collidable pairs", flush=True)
    fit(LegGapNet(), x[:, :12], distances[:, leg_pairs].amin(1), lo[:12], hi[:12], 16000,
        args.out_dir / "leg_gap_net.pt", leg_joints=list(range(12)))
    keep = [i for i in range(len(pairs)) if i not in leg_pairs and distances[:, i].min() < .099]
    y = distances[:, keep]
    structural = (y.amax(0) < .03).nonzero().flatten().tolist()
    body = BodyGapNet(len(keep))
    names = [pairs[i] for i in keep]
    # Kinematics omits the world. Every Hunter130 link has exactly one joint.
    body.pairs.copy_(torch.tensor([[m.body(a).id - 1, m.body(b).id - 1] for a, b in names]))
    fit(body, x, y, lo, hi, 12000, args.out_dir / "body_gap_net.pt", width=512,
        n_pairs=len(keep), pair_names=names, structural=structural)


if __name__ == "__main__":
    main()
