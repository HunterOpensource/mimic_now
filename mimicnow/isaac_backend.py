"""Unitree G1 via Isaac Lab / Newton (original benchmark)."""
from __future__ import annotations

import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from newton import ModelFlags

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass, instantiate, replace

from .motion import CONTROL_DT
from .robot import DEFAULT_JOINT_POS, JOINT_NAMES, USD_PATH, _kp, _kd, motor_of
from .rotations import mat_to_quat, quat_to_mat


def _actuators() -> dict[str, ImplicitActuatorCfg]:
    acts = {}
    for name in JOINT_NAMES:
        effort, vel, arm = motor_of(name)
        acts[name.replace("_joint", "")] = ImplicitActuatorCfg(
            joint_names_expr=[name],
            effort_limit_sim=effort,
            velocity_limit_sim=vel,
            stiffness=_kp(arm),
            damping=_kd(arm),
            armature=arm,
        )
    return acts


G1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        variants={"Physics": "mujoco"},
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, linear_damping=0.0, angular_damping=0.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=True),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.76), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0}),
    soft_joint_pos_limit_factor=0.9,
    actuators=_actuators(),
)


@configclass
class TrackingSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    robot = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")


def make_sim(device: str) -> SimulationContext:
    """Simulation config: 20 ms control step, 4 MuJoCo-Warp substeps, pyramidal cone, implicitfast."""
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=500, nconmax=128, cone="pyramidal", integrator="implicitfast", use_mujoco_contacts=True),
        num_substeps=4,
    )
    return sim_utils.SimulationCfg(dt=CONTROL_DT, device=device, physics=physics)


class Physics:
    def __init__(self, sim_cfg, num_envs, eval_mode):
        self.eval_mode = eval_mode
        self.sim = SimulationContext(sim_cfg)
        self.scene = instantiate(TrackingSceneCfg(num_envs=num_envs, env_spacing=0.0, replicate_physics=True))
        self.sim.reset()
        self.robot = self.scene["robot"]
        assert list(self.robot.joint_names) == JOINT_NAMES, self.robot.joint_names
        self.torso_id = self.robot.find_bodies("torso_link")[0][0]
        self.default_com = self.robot.data.body_com_pose_b.torch[:, self.torso_id, :3].clone()
        self._setup_friction()

    def _setup_friction(self):
        mgr = self.sim.backend_manager
        model = mgr.get_model()
        self._mu_view = wp.to_torch(self.robot._root_view.get_attribute("shape_material_mu", model)[:, 0])
        # ground shapes (body == -1): lowest friction of the range, since MuJoCo takes the max of a pair
        shape_body = wp.to_torch(model.shape_body)
        mu_all = wp.to_torch(model.shape_material_mu)
        mu_all[shape_body < 0] = 0.3 if not self.eval_mode else 1.0

    def apply_domain(self, xi):
        if not self.eval_mode:
            self.robot.set_coms_index(coms=(self.default_com + xi[:, -3:]).unsqueeze(1), body_ids=[self.torso_id])
        self._mu_view[:] = xi[:, :1]
        self.sim.backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    # ------------------------------------------------------------------ state
    def state(self):
        d = self.robot.data
        pose = d.root_link_pose_w.torch.clone()
        vel = d.root_link_vel_w.torch.clone()
        p = pose[:, :3] - self.scene.env_origins
        quat = pose[:, 3:7]  # Isaac Lab 3 uses xyzw
        R = quat_to_mat(torch.cat((quat[:, 3:4], quat[:, :3]), -1))
        return (p, R, vel[:, :3], vel[:, 3:6], d.joint_pos.torch.clone(), d.joint_vel.torch.clone())

    def write(self, state, *, ids=None, mask=None):
        p, R, v, w, q, qd = state
        quat = mat_to_quat(R)
        origins = self.scene.env_origins if mask is not None else self.scene.env_origins[ids]
        pose = torch.cat((p + origins, quat[:, 1:4], quat[:, 0:1]), -1)
        velocity = torch.cat((v, w), -1)
        if mask is not None:
            self.robot.write_root_link_pose_to_sim_mask(root_pose=pose, env_mask=mask)
            self.robot.write_root_link_velocity_to_sim_mask(root_velocity=velocity, env_mask=mask)
            self.robot.write_joint_position_to_sim_mask(position=q, env_mask=mask)
            self.robot.write_joint_velocity_to_sim_mask(velocity=qd, env_mask=mask)
            self.robot.set_joint_position_target_mask(target=q, env_mask=mask)
            self.robot.reset(env_mask=mask)
        else:
            self.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
            self.robot.write_root_link_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
            self.robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
            self.robot.write_joint_velocity_to_sim_index(velocity=qd, env_ids=ids)
            self.robot.set_joint_position_target_index(target=q, env_ids=ids)
            self.scene.reset(ids)

    def advance(self, target):
        self.robot.set_joint_position_target_index(target=target)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(CONTROL_DT)
