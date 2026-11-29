"""Show RPO sparse5 keypoints in MuJoCo: pelvis, torso/head, both arm ends, both ankles.

Usage:
  MUJOCO_GL=egl PYTHONPATH=src python tools/rpo/view/show_sparse5.py --out logs/rpo_sparse5_kps
  DISPLAY=:0 python tools/rpo/view/show_sparse5.py --viewer
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from partymimic.motion import sparse5_bodies
from partymimic.rpo.rpo_constants import (
    DEFAULT_JOINT_POS,
    JOINT_NAMES,
    MESH_DIR,
    MJCF_PATH,
    TRACKED_BODIES,
    KEYPOINT_POS,
)

# sparse5 order: pelvis, head, L wrist, R wrist, L ankle, R ankle
KP_RGBA = {
    "base_link": (0.15, 0.45, 1.0, 0.95),
    "torso_link": (0.15, 0.85, 0.40, 0.95),
    "left_elbow_yaw_link": (1.0, 0.20, 0.10, 0.98),
    "right_elbow_yaw_link": (1.0, 0.45, 0.08, 0.98),
    "left_ankle_roll_link": (0.95, 0.80, 0.10, 0.95),
    "right_ankle_roll_link": (0.95, 0.80, 0.10, 0.95),
}
KP_LABEL = {
    "base_link": "pelvis  base_link",
    "torso_link": "head  torso_link",
    "left_elbow_yaw_link": "L wrist  left_elbow_yaw_link",
    "right_elbow_yaw_link": "R wrist  right_elbow_yaw_link",
    "left_ankle_roll_link": "L ankle  left_ankle_roll_link",
    "right_ankle_roll_link": "R ankle  right_ankle_roll_link",
}
KP_RGB8 = {k: tuple(int(255 * c) for c in v[:3]) for k, v in KP_RGBA.items()}


def kp_names() -> list[str]:
    return [TRACKED_BODIES[i] for i in sparse5_bodies(TRACKED_BODIES)]


def add_keypoint_geoms(spec: mujoco.MjSpec, names: list[str], radius: float = 0.022) -> None:
    for name in names:
        body = spec.body(name)
        if body is None:
            raise KeyError(name)
        g = body.add_geom()
        g.name = f"kp_{name}"
        g.type = mujoco.mjtGeom.mjGEOM_SPHERE
        g.size[:] = [radius, 0.0, 0.0]
        g.rgba[:] = KP_RGBA[name]
        g.contype = 0
        g.conaffinity = 0
        g.group = 0
        g.mass = 0.0
        g.density = 0.0
        if name in KEYPOINT_POS:
            g.pos[:] = KEYPOINT_POS[name]


def apply_default_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    data.qpos[:] = 0.0
    data.qpos[0:3] = [0.0, 0.0, 0.75]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for jn in JOINT_NAMES:
        val = 0.0
        for pat, v in DEFAULT_JOINT_POS.items():
            if re.fullmatch(pat, jn):
                val = float(v)
                break
        data.qpos[model.joint(jn).qposadr[0]] = val
    mujoco.mj_forward(model, data)


def make_model() -> tuple[mujoco.MjModel, mujoco.MjData, list[str]]:
    names = kp_names()
    spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
    spec.meshdir = str(MESH_DIR)
    add_keypoint_geoms(spec, names)
    model = spec.compile()
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    return model, data, names


def legend_overlay(img: Image.Image, names: list[str]) -> Image.Image:
    draw = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.load_default(size=18) if hasattr(ImageFont, "load_default") else ImageFont.load_default()
    x0, y0 = 16, 16
    pad, row_h = 8, 26
    w = 340
    h = pad * 2 + row_h * (1 + len(names))
    draw.rectangle((x0, y0, x0 + w, y0 + h), fill=(12, 14, 18, 180))
    draw.text((x0 + pad, y0 + pad), "sparse5 keypoints", fill=(240, 240, 240, 255), font=font)
    for i, name in enumerate(names):
        y = y0 + pad + row_h * (i + 1)
        rgb = KP_RGB8[name]
        draw.ellipse((x0 + pad, y + 4, x0 + pad + 14, y + 18), fill=rgb + (255,))
        draw.text((x0 + pad + 22, y), KP_LABEL[name], fill=(235, 235, 235, 255), font=font)
    return img


def render_views(model: mujoco.MjModel, data: mujoco.MjData, names: list[str], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, 720, 1280)
    cam = mujoco.MjvCamera()
    looks = [
        ("front", 2.6, 180.0, 0.0),
        ("back", 2.6, 0.0, 0.0),
        ("side", 2.6, 90.0, 0.0),
    ]
    paths: list[Path] = []
    look = data.xpos[model.body("torso_link").id].copy()
    for tag, dist, az, el in looks:
        cam.lookat[:] = look
        if tag == "wrists":
            cam.lookat[:] = 0.5 * (
                data.xpos[model.body("left_elbow_yaw_link").id]
                + data.xpos[model.body("right_elbow_yaw_link").id]
            )
        if tag == "head":
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "kp_torso_link")
            cam.lookat[:] = data.geom_xpos[gid]
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        renderer.update_scene(data, camera=cam)
        img = Image.fromarray(renderer.render())
        img = legend_overlay(img, names)
        p = out / f"{tag}.png"
        img.save(p)
        paths.append(p)
    return paths


def launch_viewer(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data) as v:
        v.cam.lookat[:] = data.xpos[model.body("torso_link").id]
        v.cam.distance = 2.5
        v.cam.azimuth = 135.0
        v.cam.elevation = -15.0
        print("MuJoCo viewer: small spheres = sparse5. Close the window to exit.", flush=True)
        while v.is_running():
            v.sync()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--viewer", action="store_true")
    a = ap.parse_args()
    model, data, names = make_model()
    print("sparse5:", names, flush=True)
    for n in names:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"kp_{n}")
        p = data.geom_xpos[gid]
        src = "offset" if n in KEYPOINT_POS else "body origin"
        print(f"  {n:24s}  {p[0]:+.3f} {p[1]:+.3f} {p[2]:+.3f}  ({src})", flush=True)
    if a.out:
        for p in render_views(model, data, names, Path(a.out)):
            print("wrote", p, flush=True)
    if a.viewer:
        launch_viewer(model, data)


if __name__ == "__main__":
    main()
