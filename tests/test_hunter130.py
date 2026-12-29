"""CPU coverage, plus a short MuJoCo-Warp round trip when CUDA is available."""
# ruff: noqa: E402  # Select the robot or set up the repository path before local imports.
import json
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
import pytest
import torch
import yaml

from mimicnow import select_robot

select_robot("hunter130")

from mimicnow.adaptive_actor_replay import load_taxonomy
from mimicnow.body_positions import BodyPositions
from mimicnow.buffer import FIELDS
from mimicnow.compact_motion import CompactMotionLib
from mimicnow.hunter_backend import Physics, launch_simulation, make_model, make_sim
from mimicnow.kinematics import Kinematics
from mimicnow.mdp import (CRITIC_EXTRA, INV_DIM, MDP, OBS_DIM, STATE_DIM, XI_DIM,
                          flatten_state, normalize_xi, unflatten_state)
from mimicnow.motion import MotionLib, STATE_WIDTH
from mimicnow.networks import Policy, WorldModel
from mimicnow.robot import (GOAL_DIM, HUNTER_MOTORS, JOINT_NAMES, MJCF_PATH, NUM_J,
                            TRACKED_BODIES, default_joint_pos_list)
from mimicnow.rotations import quat_to_mat
from mimicnow.self_collision import Admissibility, LegClearance
from mimicnow.start_state import LegSeparator
from mimicnow.symmetry import Mirror
from tools.prepare_curricula import categories, sha256_file

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def kin():
    return Kinematics("cpu")


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    base = tmp_path_factory.mktemp("store")
    n = 60
    names = ["stand", "walk"]
    frames = np.zeros((2 * n, STATE_WIDTH), dtype=np.float32)
    frames[:, 2] = .68
    frames[:, 3:12] = np.eye(3).ravel()
    frames[:, 18:18 + NUM_J] = default_joint_pos_list()
    frames[n:, 0] = np.arange(n) / 50.
    frames[n:, 12] = 1.
    frames[n:, 18] += frames[n:, 0] * .1
    frames[n:, 18 + NUM_J] = .1
    np.save(base / "states.npy", frames)
    library = base / "library.json"
    motions = [dict(name=name, resampled_frames=n) for name in names]
    library.write_text(json.dumps(dict(robot="hunter130", joint_names=JOINT_NAMES, fps=50,
                                       num_frames=len(frames), motions=motions)))
    rows = [dict(filename=name, package="test", category="test", content_name=name) for name in names]
    taxonomy = categories(names, rows, sha256_file(library), "")
    (base / "categories.json").write_text(json.dumps(taxonomy))
    return base


def test_original_mesh_collisions_and_drives():
    original = mujoco.MjModel.from_xml_path(MJCF_PATH)
    model = make_model()
    assert model.nq == 32 and model.nv == 31 and model.nu == NUM_J == 25
    assert model.nmesh == original.nmesh == 26
    np.testing.assert_array_equal(model.exclude_signature, original.exclude_signature)
    np.testing.assert_array_equal(model.mesh_vertnum, original.mesh_vertnum)
    np.testing.assert_allclose(model.mesh_vert, original.mesh_vert)
    for i in range(original.ngeom):
        a = original.geom(i)
        if not a.contype[0]:
            continue
        b = model.geom(a.name)
        assert b.type[0] == mujoco.mjtGeom.mjGEOM_MESH
        for key in ("contype", "conaffinity", "condim", "priority", "bodyid", "dataid", "size", "pos", "quat"):
            np.testing.assert_allclose(getattr(a, key), getattr(b, key))
    for i, name in enumerate(JOINT_NAMES):
        motor = HUNTER_MOTORS[name]
        assert model.joint(i + 1).name == name
        assert model.actuator_trnid[i, 0] == i + 1
        assert model.dof_armature[6 + i] == motor["armature"]
        assert model.actuator_gainprm[i, 0] == motor["stiffness"]
        assert -model.actuator_biasprm[i, 2] == motor["damping"]
        np.testing.assert_allclose(model.actuator_forcerange[i], [-motor["effort"], motor["effort"]])


def test_fk_matches_mujoco(kin):
    model = mujoco.MjModel.from_xml_path(MJCF_PATH)
    d = mujoco.MjData(model)
    rng = np.random.default_rng(3)
    d.qpos[3:7] = np.array([.8, .4, .2, .4])
    d.qpos[7:] = np.array(default_joint_pos_list()) + rng.normal(0, .05, 25)
    d.qvel[:] = rng.normal(size=model.nv)
    mujoco.mj_forward(model, d)
    q, v = (torch.tensor(x[None], dtype=torch.float32) for x in (d.qpos, d.qvel))
    R = quat_to_mat(q[:, 3:7])
    S = (q[:, :3], R, v[:, :3], (R @ v[:, 3:6, None]).squeeze(-1), q[:, 7:], v[:, 6:])
    pos, rot, vel, ang = kin.forward(*S)
    torch.testing.assert_close(BodyPositions(kin)(S[0], R, S[4]), pos)
    assert len(TRACKED_BODIES) == 14 and TRACKED_BODIES[-1] == "right_wrist_roll_link"
    for i, name in enumerate(TRACKED_BODIES):
        body = model.body(name).id
        jacp, jacr = np.empty((2, 3, model.nv))
        mujoco.mj_jacBody(model, d, jacp, jacr, body)
        for value, ref in ((pos, d.xpos[body]), (rot, d.xmat[body].reshape(3, 3)),
                           (vel, jacp @ d.qvel), (ang, jacr @ d.qvel)):
            np.testing.assert_allclose(value[0, i], ref, atol=2e-6)


def test_motion_and_curriculum(store, kin):
    full = MotionLib(store, kin, "cpu")
    compact = CompactMotionLib(store, kin, "cpu")
    assert full.states.shape == (120, 68) and STATE_WIDTH == 68
    assert load_taxonomy(store / "categories.json", full)["motion_count"] == 2
    torch.testing.assert_close(full.q[60:, 0] - full.q[0, 0], torch.arange(60) * .002)
    torch.testing.assert_close(full.qd[60:, 0], torch.full((60,), .1))
    torch.testing.assert_close(full.root_v[60:, 0], torch.ones(60))
    f = torch.tensor([0, 58, 60, 118])
    assert full.future_frames(f, 10)[1].tolist() == [59] * 10
    torch.testing.assert_close(compact.goal(f, 10), full.goal(f, 10), atol=.001, rtol=.001)


def test_policy_and_world_model(store, kin):
    lib = MotionLib(store, kin, "cpu")
    mdp = MDP(kin, lib, torch.tensor(default_joint_pos_list()))
    f = torch.tensor([10, 70])
    state = lib.ref_state(f)
    xi = torch.zeros(2, XI_DIM)
    flat = flatten_state(state)
    assert flat.shape == (2, 63) and STATE_DIM == 63 and XI_DIM == 29
    assert FIELDS["a"][0] == FIELDS["a_prev"][0] == 25
    for a, b in zip(state, unflatten_state(flat)):
        torch.testing.assert_close(a, b)
    obs = mdp.obs(state, torch.zeros(2, NUM_J), xi, f).unsqueeze(1).repeat(1, 10, 1)
    goal = lib.goal(f, 10)
    assert obs.shape == (2, 10, 87) and goal.shape == (2, 650)
    assert OBS_DIM == 87 and GOAL_DIM == 65
    policy = Policy(OBS_DIM, GOAL_DIM * 10, hidden=(32,), action_prior="reference_pd", action_prior_rho=.25)
    policy.set_symmetric()
    a = policy(obs, goal)
    mirror = Mirror(10, "cpu")
    b = policy(obs[..., mirror.obs_perm] * mirror.obs_sign, goal[..., mirror.goal_perm] * mirror.goal_sign)
    torch.testing.assert_close(b, a[..., mirror.act_perm] * mirror.act_sign)
    torch.testing.assert_close(policy.prior(torch.zeros_like(a), goal),
                               policy.prior.from_reference(lib.q[f + 1], lib.qd[f + 1]))
    xn = normalize_xi(xi)
    pred = WorldModel(hidden=(32,)).step(state, a, xn)
    assert mdp.critic_features(pred, f, xn).shape[-1] == INV_DIM + CRITIC_EXTRA
    reward = mdp.reward(pred, f, a, a)
    cost = LegClearance("cpu").cost(pred) + Admissibility("cpu", lib).cost(pred, f)
    (cost - reward).mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in policy.parameters())
    assert torch.isfinite(LegSeparator(kin, "cpu")(state[4])[0]).all()


def test_reject_bad_joint_order_and_robot(tmp_path, store, kin):
    meta = json.loads((store / "library.json").read_text())
    for update in ({"robot": "g1"}, {"joint_names": JOINT_NAMES[::-1]}):
        (tmp_path / "library.json").write_text(json.dumps({**meta, **update}))
        with pytest.raises(ValueError, match="does not match"):
            MotionLib(tmp_path, kin, "cpu")


def test_original_g1_checkpoint():
    # A new process ensures the default profile is used, including for old checkpoints.
    subprocess.run([sys.executable, "-c", """
import torch
from mimicnow.mdp import OBS_DIM, NUM_J, STATE_DIM, XI_DIM
from mimicnow.robot import GOAL_DIM
from mimicnow.networks import Policy
assert (NUM_J, OBS_DIM, GOAL_DIM, STATE_DIM, XI_DIM) == (29, 99, 73, 71, 33)
ck = torch.load("checkpoints/mimicnow_seed0.pt", map_location="cpu", weights_only=True)
arch = ck["architecture"]
pi = Policy(OBS_DIM, GOAL_DIM * 10, hidden=arch["policy_hidden"], action_prior=arch["action_prior"],
            action_prior_rho=arch["action_prior_rho"])
pi.load_state_dict(ck["pi"])
assert pi(torch.zeros(1, 10, 99), torch.zeros(1, 730)).shape == (1, 29)
"""], cwd=ROOT, check=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_write_mask_and_step(store, kin):
    cfg = make_sim("cuda:0")
    with launch_simulation(cfg, None):
        lib = MotionLib(store, kin, cfg.device, reserve_gib=0.)
        physics = Physics(cfg, 2, True)
        xi = torch.zeros(2, XI_DIM, device=cfg.device)
        xi[:, 0] = 1.
        physics.apply_domain(xi)
        f = torch.tensor([60, 62], device=cfg.device)
        state = list(lib.ref_state(f))
        state[3] = torch.ones_like(state[3])
        physics.write(state, ids=torch.arange(2, device=cfg.device))
        physics.write(lib.ref_state(f + 1), mask=torch.tensor([True, False], device=cfg.device))
        for current, orig, shifted in zip(physics.state(), state, lib.ref_state(f + 1)):
            torch.testing.assert_close(current[0], shifted[0])
            torch.testing.assert_close(current[1], orig[1])
        for _ in range(3):
            physics.advance(state[4])
        assert torch.isfinite(flatten_state(physics.state())).all()
        torch.testing.assert_close(physics.data.time.numpy(), np.full(2, .06, dtype=np.float32))


def test_hunter_training_config_matches_upstream():
    from mimicnow.config import parse_args
    from scripts.train import yaml_to_argv

    def load(name):
        cfg = yaml.safe_load((ROOT / "configs" / name).read_text())
        return vars(parse_args(yaml_to_argv(cfg)))

    expected = load("mimicnow.yaml")
    expected.update(robot="hunter130", motion_dir="data/hunter130_50hz",
                    adaptive_actor_taxonomy="data/hunter130_50hz/categories.json", num_envs=4096)
    assert load("hunter130.yaml") == expected


def test_training_defaults_and_guard():
    from mimicnow.config import parse_args

    assert parse_args([]).motion_dir == "data/bones_seed/g1_50hz"
    hunter = parse_args(["--robot", "hunter130", "--motion_dir", "other_clips"])
    assert hunter.adaptive_actor_taxonomy == "other_clips/categories.json"
    result = subprocess.run([sys.executable, "scripts/evaluate.py", "--robot", "hunter130",
                             "--checkpoint", "checkpoints/mimicnow_seed0.pt", "--output", "unused.json"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0 and "Checkpoint is for g1" in result.stderr
