"""Batched Hunter130 physics directly from the MJCF, using MuJoCo-Warp."""
from contextlib import contextmanager
from dataclasses import dataclass

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from .motion import CONTROL_DT
from .robot import HUNTER_MOTORS, JOINT_NAMES, MJCF_PATH
from .rotations import mat_to_quat, quat_to_mat

SUBSTEPS = 4


@dataclass
class SimCfg:
    device: str


def make_sim(device):
    return SimCfg(device)


@contextmanager
def launch_simulation(cfg, args):
    # Physics and the Torch state/target writes must execute on the same stream.
    wp.init()
    original = torch.cuda.current_stream(cfg.device)
    stream = torch.cuda.Stream(device=cfg.device)
    stream.wait_stream(original)
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        yield
    original.wait_stream(stream)


def make_model():
    spec = mujoco.MjSpec.from_file(MJCF_PATH)
    spec.option.timestep = CONTROL_DT / SUBSTEPS
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    spec.option.iterations = 10
    spec.option.ls_iterations = 20
    spec.compiler.discardvisual = True
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, .1],
                            friction=[.3, .005, .0001])
    joints = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    if [j.name for j in joints] != JOINT_NAMES:
        raise ValueError("Hunter130 MJCF joint order must match the policy")
    for joint in joints:
        motor = HUNTER_MOTORS[joint.name]
        effort = motor["effort"]
        joint.armature = motor["armature"]
        joint.actfrcrange = [-effort, effort]
        joint.actfrclimited = True
        drive = spec.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                  forcelimited=True, forcerange=[-effort, effort])
        drive.set_to_position(kp=motor["stiffness"], kv=motor["damping"])
    return spec.compile()


class Physics:
    def __init__(self, cfg, count, eval_mode):
        self.mj = make_model()
        self.model = mjw.put_model(self.mj)
        self.data = mjw.make_data(self.mj, nworld=count, nconmax=128, njmax=500)
        self.qpos = wp.to_torch(self.data.qpos)
        self.qvel = wp.to_torch(self.data.qvel)
        self.ctrl = wp.to_torch(self.data.ctrl)
        self.warm = wp.to_torch(self.data.qacc_warmstart)
        self.torso = self.mj.body("torso_link").id
        self.com = wp.to_torch(self.model.body_ipos)[0, self.torso].clone()
        # Fields that vary by world and the inertia terms derived from the COM.
        for owner, names in ((self.model, ("body_ipos", "geom_friction", "body_invweight0",
                                           "dof_invweight0", "actuator_acc0")),
                             (self.model.stat, ("meaninertia",))):
            for name in names:
                field = getattr(owner, name)
                tensor = wp.to_torch(field)
                expanded = tensor.expand(count, *tensor.shape[1:]).clone()
                setattr(owner, name, wp.from_torch(expanded, dtype=field.dtype))
        self.graph = None

    def apply_domain(self, xi):
        wp.to_torch(self.model.geom_friction)[:, :, 0] = xi[:, :1]
        wp.to_torch(self.model.body_ipos)[:, self.torso] = self.com + xi[:, -3:]
        mjw.set_const_0(self.model, self.data)

    def state(self):
        q, v = self.qpos.clone(), self.qvel.clone()
        R = quat_to_mat(q[:, 3:7])
        # A MuJoCo free joint stores translation velocity in world axes and angular velocity in body axes.
        w = (R @ v[:, 3:6, None]).squeeze(-1)
        return q[:, :3], R, v[:, :3], w, q[:, 7:], v[:, 6:]

    def write(self, state, *, ids=None, mask=None):
        p, R, v, w, q, qd = state
        local_w = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
        qpos = torch.cat((p, mat_to_quat(R), q), -1)
        qvel = torch.cat((v, local_w, qd), -1)
        for dst, src in ((self.qpos, qpos), (self.qvel, qvel), (self.ctrl, q)):
            if mask is None:
                dst[ids] = src
            else:
                torch.where(mask[:, None], src, dst, out=dst)
        if mask is None:
            self.warm[ids] = 0
        else:
            self.warm.masked_fill_(mask[:, None], 0.)

    def advance(self, target):
        self.ctrl.copy_(target)
        if self.graph is None:
            # First step compiles kernels. Capture subsequent substeps without advancing the state.
            mjw.step(self.model, self.data)
            with wp.ScopedCapture() as capture:
                mjw.step(self.model, self.data)
            self.graph = capture.graph
        else:
            wp.capture_launch(self.graph)
        for _ in range(SUBSTEPS - 1):
            wp.capture_launch(self.graph)
