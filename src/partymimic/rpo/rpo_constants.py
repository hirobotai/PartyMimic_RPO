"""RoboParty RPO (23 DoF) for PartyMimic, reading any4hdmi qpos motions.

MJCF / URDF / meshes live in ``assets/rpo``. HDMI clips are
``qpos`` (T, 30) = root xyz + wxyz + 23 joints at 50 Hz.
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from partymimic.motion import load_hdmi
from partymimic.robot import RobotSpec

REPO = Path(__file__).resolve().parents[3]
RPO_ROOT = REPO / "assets" / "rpo"
MJCF_PATH = RPO_ROOT / "mjcf" / "rpo.xml"
MESH_DIR = RPO_ROOT / "meshes"
URDF_PATH = RPO_ROOT / "urdf" / "rpo.urdf"
HDMI_DIR = Path(os.environ["HDMI"]) if os.environ.get("HDMI") else REPO / "data" / "rpo_hdmi"

JOINT_NAMES = (
    "left_thigh_yaw_joint",
    "left_thigh_roll_joint",
    "left_thigh_pitch_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_thigh_yaw_joint",
    "right_thigh_roll_joint",
    "right_thigh_pitch_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "torso_joint",
    "left_arm_pitch_joint",
    "left_arm_roll_joint",
    "left_arm_yaw_joint",
    "left_elbow_pitch_joint",
    "left_elbow_yaw_joint",
    "right_arm_pitch_joint",
    "right_arm_roll_joint",
    "right_arm_yaw_joint",
    "right_elbow_pitch_joint",
    "right_elbow_yaw_joint",
)

TRACKED_BODIES = (
    "base_link",
    "left_thigh_yaw_link",
    "left_thigh_pitch_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_thigh_yaw_link",
    "right_thigh_pitch_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_arm_yaw_link",
    "left_elbow_yaw_link",
    "right_arm_yaw_link",
    "right_elbow_yaw_link",
)

# sparse5 sites in the body frame, after the MJCF mesh geom offset.
# Same idea as SONIC vr_3point_body_offset (wrist link + head above torso), on RPO links.
# wrist: center of the elbow_yaw STL end-cap farthest from the elbow joint (+X, ~14 cm).
# head: center of the torso STL top face, 10 cm above it (centroid xy sits left of that face).
WRIST_TIP_POS = {
    "left_elbow_yaw_link": (0.137693, 0.0, 0.0),
    "right_elbow_yaw_link": (0.137693, 0.0, 0.0),
}
HEAD_POS = {
    "torso_link": (0.0, 0.0, 0.341676),
}
KEYPOINT_POS = {**WRIST_TIP_POS, **HEAD_POS}

DEFAULT_JOINT_POS = {
    ".*_thigh_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    "left_arm_pitch_joint": 0.18,
    "left_arm_roll_joint": 0.06,
    "left_elbow_pitch_joint": 0.78,
    "right_arm_pitch_joint": 0.18,
    "right_arm_roll_joint": -0.06,
    "right_elbow_pitch_joint": 0.78,
}

# mimic-lite rpo.py: (stiffness, damping, effort, armature)
ACTUATORS = (
    (".*_thigh_yaw_joint|.*_thigh_roll_joint|.*_thigh_pitch_joint", 100.0, 3.3, 120.0, 0.01),
    (".*_knee_joint", 150.0, 5.0, 120.0, 0.01),
    (".*_ankle_pitch_joint|.*_ankle_roll_joint", 40.0, 2.0, 27.0, 0.01),
    ("torso_joint", 150.0, 5.0, 120.0, 0.01),
    (".*_arm_pitch_joint|.*_arm_roll_joint|.*_arm_yaw_joint", 40.0, 2.0, 27.0, 0.01),
    (".*_elbow_pitch_joint", 30.0, 1.5, 27.0, 0.01),
    (".*_elbow_yaw_joint", 20.0, 1.0, 27.0, 0.01),
)

# Left-right mirror signs in JOINT_NAMES order (torso yaw flips; pitch keeps sign).
MIRROR_SIGN = (
    -1.0, -1.0, 1.0, 1.0, 1.0, -1.0,
    -1.0, -1.0, 1.0, 1.0, 1.0, -1.0,
    -1.0,
    1.0, -1.0, -1.0, 1.0, -1.0,
    1.0, -1.0, -1.0, 1.0, -1.0,
)


def _actuator_of(joint: str) -> tuple[float, float, float, float]:
    import re

    for pat, kp, kd, eff, arm in ACTUATORS:
        if re.fullmatch(pat, joint):
            return kp, kd, eff, arm
    raise KeyError(joint)


def get_spec() -> mujoco.MjSpec:
    if not MJCF_PATH.is_file():
        raise FileNotFoundError(f"RPO MJCF not found: {MJCF_PATH}")
    if not MESH_DIR.is_dir():
        raise FileNotFoundError(f"RPO meshes not found: {MESH_DIR}")
    spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
    spec.meshdir = str(MESH_DIR)
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    ground = spec.geom("ground")
    if ground is not None:
        spec.delete(ground)
    for light in list(spec.lights):
        spec.delete(light)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    for hfield in list(spec.hfields):
        spec.delete(hfield)
    for body in spec.bodies:
        if body.name in ("", "world"):
            continue
        for index, geom in enumerate(body.geoms):
            suffix = "" if index == 0 else f"_{index}"
            geom.name = f"{body.name}_collision{suffix}"
            geom.contype = 1
            geom.conaffinity = 1
            geom.condim = 3
            geom.group = 3
    return spec


def get_robot_cfg() -> EntityCfg:
    acts = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(pat,),
            stiffness=kp,
            damping=kd,
            effort_limit=eff,
            armature=arm,
        )
        for pat, kp, kd, eff, arm in ACTUATORS
    )
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.75),
            joint_pos=DEFAULT_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=acts, soft_joint_pos_limit_factor=0.9),
    )


SPEC = RobotSpec(
    name="rpo",
    mjcf_path=str(MJCF_PATH),
    joint_names=JOINT_NAMES,
    tracked_bodies=TRACKED_BODIES,
    default_joint_pos=DEFAULT_JOINT_POS,
    action_scale={n: 0.25 * _actuator_of(n)[2] / _actuator_of(n)[0] for n in JOINT_NAMES},
    com_body="torso_link",
    com_range=((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)),
    robot_cfg=get_robot_cfg,
    motion_dir=str(HDMI_DIR),
    motion_glob="**/*.npz",
    load_motion=load_hdmi,
    mirror_sign=MIRROR_SIGN,
    tracked_offsets=KEYPOINT_POS,
)
