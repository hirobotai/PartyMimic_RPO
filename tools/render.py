"""Render recorded evaluation trajectories (python -m partymimic.evaluate --record) with MuJoCo (EGL).

The simulated robot is drawn solid. The reference is a translucent ghost: a second robot, or — when the
traj has ``ref_soma`` (26 SMPL/SOMA points) — a human skeleton. Pico replay should use the human ghost.

Usage: MUJOCO_GL=egl python tools/render.py traj.npz out.mp4 --robot rpo --ghost human
"""

import argparse
import os
import re
import shutil
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from partymimic.robot import RobotSpec, get_robot

# SOMA / SONIC 26 points (extract_soma_bvh.SOMA_JOINTS). Parent index, -1 = hips.
SOMA_PARENT = (-1, 0, 1, 2, 3, 4, 3, 6, 7, 8, 9, 9, 3, 12, 13, 14, 15, 15, 0, 18, 19, 20, 0, 22, 23, 24)
SOMA_HEAD = 5


def two_robot_xml(robot: RobotSpec, clean: bool = False, ghost_alpha: float = 0.25, white: bool = False) -> str:
    xml = open(robot.mjcf_path).read()
    mjcf_dir = os.path.dirname(os.path.abspath(robot.mjcf_path))
    xml = re.sub(r'meshdir="([^"]*)"', lambda m: 'meshdir="' + os.path.join(mjcf_dir, m.group(1)) + '/"', xml)
    # robot MJCFs (RPO) already ship a ground plane; a second infinite floor z-fights into white horizon bands
    xml = re.sub(r'<geom[^>]*name="ground"[^/]*/>', "", xml)
    xml = re.sub(r'<geom[^>]*name="floor"[^/]*/>', "", xml)
    body = xml[xml.index(f'<body name="{robot.tracked_bodies[0]}"') : xml.index("</worldbody>")]
    ghost = re.sub(r' name="([^"]+)"', r' name="ref_\1"', body)
    ghost_rgb = "0.12 0.47 0.98" if white else "0.35 0.65 1.0"
    ghost = re.sub(r'rgba="[^"]*"', f'rgba="{ghost_rgb} {ghost_alpha}"', ghost)
    ghost = re.sub(r' (contype|conaffinity|group)="[^"]*"', "", ghost)
    ghost = ghost.replace("<geom ", '<geom contype="0" conaffinity="0" group="1" ')
    scene = """
    <light pos="0 0 6" dir="0 0 -1" directional="true" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="0" conaffinity="0"/>
    """
    xml = xml.replace("</worldbody>", ghost + scene + "</worldbody>")
    return _finish_scene_xml(xml, clean, white)


def robot_only_xml(robot: RobotSpec, clean: bool = False, white: bool = False) -> str:
    """Robot MJCF plus a floor; the SMPL human is overlaid in the renderer, not a second robot."""
    xml = open(robot.mjcf_path).read()
    mjcf_dir = os.path.dirname(os.path.abspath(robot.mjcf_path))
    xml = re.sub(r'meshdir="([^"]*)"', lambda m: 'meshdir="' + os.path.join(mjcf_dir, m.group(1)) + '/"', xml)
    xml = re.sub(r'<geom[^>]*name="ground"[^/]*/>', "", xml)
    xml = re.sub(r'<geom[^>]*name="floor"[^/]*/>', "", xml)
    scene = """
    <light pos="0 0 6" dir="0 0 -1" directional="true" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="0" conaffinity="0"/>
    """
    xml = xml.replace("</worldbody>", scene + "</worldbody>")
    return _finish_scene_xml(xml, clean, white)


def _finish_scene_xml(xml: str, clean: bool, white: bool) -> str:
    assets = """
    <texture name="grid" type="2d" builtin="checker" rgb1="0.92 0.93 0.94" rgb2="0.80 0.82 0.85" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.95 0.96 0.98" rgb2="0.75 0.8 0.88" width="256" height="256"/>
    """
    if clean:  # page style: near-white sky and a faint floor grid, so the video blends into a light page
        assets = assets.replace('rgb1="0.92 0.93 0.94" rgb2="0.80 0.82 0.85"', 'rgb1="0.965 0.965 0.972" rgb2="0.925 0.925 0.935"')
        assets = assets.replace('reflectance="0.1"', 'reflectance="0.03" emission="0.75"')
        assets = assets.replace('rgb1="0.95 0.96 0.98" rgb2="0.75 0.8 0.88"', 'rgb1="1 1 1" rgb2="0.96 0.96 0.97"')
    if white:  # paper style: white background, no floor grid, only the robots' soft shadows
        assets = """
    <texture name="grid" type="2d" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="64" height="64"/>
    <material name="grid" texture="grid" reflectance="0" emission="0.6"/>
    <texture name="sky" type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="64" height="64"/>
    """
    xml = xml.replace("<asset>", "<asset>" + assets, 1)
    if "<visual>" not in xml:
        xml = xml.replace("<asset>", '<visual><global offwidth="1920" offheight="1080"/><quality shadowsize="4096"/></visual>\n  <asset>', 1)
    return xml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traj")
    ap.add_argument("out")
    ap.add_argument("--robot", type=str, default="g1")
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--title", type=str, default="")
    ap.add_argument("--clean", action="store_true", help="page style: light background, no text overlay")
    ap.add_argument("--white", action="store_true", help="paper style: white background, floor not visible, saturated blue "
                    "reference, no text or badge (captions are added when composing panels)")
    ap.add_argument("--ghost_alpha", type=float, default=0.25, help="opacity of the reference ghost (0 hides it)")
    ap.add_argument("--distance", type=float, default=3.6)
    ap.add_argument("--azimuth", type=float, default=135.0)
    ap.add_argument("--elevation", type=float, default=-12.0)
    ap.add_argument("--global_ghost", action="store_true", help="draw the reference at its global xy instead of anchored to the robot")
    ap.add_argument("--ghost", choices=("auto", "robot", "human"), default="auto",
                    help="auto: human skeleton if traj has ref_soma, else a second robot")
    ap.add_argument("--human_offset", type=float, nargs=3, default=(0.9, 0.0, 0.0), metavar=("X", "Y", "Z"),
                    help="world offset of the SMPL ghost relative to the clip root xy (default: 0.9 m to the side)")
    ap.add_argument("--drive", choices=("auto", "policy", "ref"), default="auto",
                    help="auto/policy: solid robot is the ONNX sim rollout. ref: HDMI retarget playback (not inference)")
    a = ap.parse_args()

    d = dict(np.load(a.traj))
    names = list(d["names"])
    robot = get_robot(a.robot)
    nq = 7 + robot.num_joints
    lookat_z = float(np.median(d["ref_root_p"][:, 2]))
    has_soma = "ref_soma" in d
    ghost = "human" if a.ghost == "auto" and has_soma else ("human" if a.ghost == "human" else "robot")
    if ghost == "human" and not has_soma:
        raise SystemExit("traj has no ref_soma (26 SMPL/SOMA points); record it from play_token_pico.py or pass --ghost robot")
    drive = "ref" if a.drive == "ref" else "policy"
    xml = robot_only_xml(robot, a.clean or a.white, a.white) if ghost == "human" else two_robot_xml(
        robot, a.clean or a.white, a.ghost_alpha, a.white)
    model = mujoco.MjModel.from_xml_string(xml)
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.55
    model.vis.map.haze = 0.0  # default haze paints a white band on infinite floors
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, a.height, a.width)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = a.distance, a.azimuth, a.elevation
    font = ImageFont.load_default(size=22) if hasattr(ImageFont, "load_default") else None
    clips = a.clips or names
    ff = subprocess.Popen(
        [_ffmpeg_bin(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{a.width}x{a.height}", "-r", str(a.fps),
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    stride = int(round(50 / a.fps))
    for clip in clips:
        c = names.index(clip)
        T = d["root_p"].shape[0]
        alive = d["alive"][:, c]
        t0 = int(a.start * 50)
        t1 = t0 + int(a.seconds * 50)
        # the recording ends once every clip has ended: after its end a clip shows its last state, the clock runs on
        first_end = int(np.argmin(alive)) if not alive.all() else None
        for t in range(t0, t1, stride):
            ended = drive == "policy" and first_end is not None and t >= first_end
            fell_at = first_end if ended else None
            tt = min(t, T - 1)
            f_clip = int(d["clip_start"][c]) + t
            f_clip = min(f_clip, int(d["clip_start"][c] + d["clip_len"][c] - 1), d["ref_q"].shape[0] - 1)
            f = f_clip if ghost == "human" or drive == "ref" else int(d["f"][tt, c])
            if drive == "ref":
                data.qpos[0:3] = d["ref_root_p"][f]
                data.qpos[3:7] = _mat_to_quat(d["ref_root_R"][f])
                data.qpos[7:nq] = d["ref_q"][f]
                robot_xy = d["ref_root_p"][f]
            else:
                data.qpos[0:3] = d["root_p"][tt, c]
                data.qpos[3:7] = d["root_quat"][tt, c]
                data.qpos[7:nq] = d["q"][tt, c]
                robot_xy = d["root_p"][tt, c]
            if ghost == "robot":
                data.qpos[nq : nq + 3] = d["ref_root_p"][f]
                if not a.global_ghost:  # anchor the reference to the robot's xy, as the tracking reward does
                    data.qpos[nq : nq + 2] = robot_xy[:2]
                data.qpos[nq + 3 : nq + 7] = _mat_to_quat(d["ref_root_R"][f])
                data.qpos[nq + 7 : 2 * nq] = d["ref_q"][f]
            mujoco.mj_kinematics(model, data)
            if ghost == "human":
                # 26 points are hips-relative; translate by the CLIP root (HDMI path), not the policy robot,
                # so a walking SMPL actually travels instead of moonwalking in place.
                hip = np.zeros(3) if a.global_ghost else d["ref_root_p"][f]
                pts = _soma_world(d["ref_soma"][f], hip, a.human_offset, a.global_ghost)
                look = 0.5 * (np.asarray(robot_xy[:2], dtype=np.float64) + pts[0, :2])
                cam.lookat[:] = [look[0], look[1], lookat_z]
                cam.distance = float(a.distance) + 0.3 * float(np.linalg.norm(robot_xy[:2] - pts[0, :2]))
            else:
                cam.lookat[:] = [robot_xy[0], robot_xy[1], lookat_z]
            renderer.update_scene(data, camera=cam)
            if ghost == "human":
                rgba = np.array((0.12, 0.47, 0.98, a.ghost_alpha) if a.white else (0.35, 0.65, 1.0, max(a.ghost_alpha, 0.45)),
                                dtype=np.float32)
                _draw_human(renderer.scene, pts, rgba)
            img = Image.fromarray(renderer.render())
            if a.clean or a.white:  # no text; with --clean a small badge once the clip has terminated
                if fell_at is not None and not a.white:
                    draw = ImageDraw.Draw(img)
                    s = max(1, a.height // 540)
                    bf = ImageFont.load_default(size=20 * s) if hasattr(ImageFont, "load_default") else None
                    bb = draw.textbbox((24 * s, 20 * s), "terminated", font=bf)
                    draw.rounded_rectangle((bb[0] - 12 * s, bb[1] - 7 * s, bb[2] + 12 * s, bb[3] + 7 * s), radius=14 * s, fill=(235, 104, 52))
                    draw.text((24 * s, 20 * s), "terminated", fill=(255, 255, 255), font=bf)
                ff.stdin.write(np.asarray(img).tobytes())
                continue
            draw = ImageDraw.Draw(img)
            # the clock keeps running after a termination (the robot is frozen at its last state), so videos of
            # several policies stay in sync
            label = f"{a.title}  {clip}  t={t * 0.02:5.1f}s"
            if fell_at is not None:
                label += f"  [terminated at {fell_at * 0.02:.1f}s]"
            ghost_txt = ("solid: HDMI retarget playback   blue: SMPL human"
                         if ghost == "human" and drive == "ref" else
                         "solid: ONNX inference (Warp)   blue: SMPL command" if ghost == "human" else
                         f"solid: simulated {robot.name} policy (mjlab + MuJoCo-Warp)   blue ghost: reference")
            for xy, txt in (((16, 12), label), ((16, a.height - 38), ghost_txt)):
                bb = draw.textbbox(xy, txt, font=font)
                draw.rectangle((bb[0] - 6, bb[1] - 4, bb[2] + 6, bb[3] + 4), fill=(255, 255, 255))
                draw.text(xy, txt, fill=(20, 20, 20), font=font)
            ff.stdin.write(np.asarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    print("wrote", a.out)


def _soma_world(local: np.ndarray, hip_p: np.ndarray, offset, global_xy: bool) -> np.ndarray:
    """Hips-relative Z-up 26 points → world: feet on the floor, XY from the clip/root path + side offset."""
    pts = np.asarray(local, dtype=np.float64).reshape(26, 3).copy()
    pts[:, 2] -= pts[:, 2].min()
    off = np.asarray(offset, dtype=np.float64)
    origin = np.array([0.0, 0.0, 0.0]) if global_xy else np.array([hip_p[0], hip_p[1], 0.0], dtype=np.float64)
    return pts + origin + off


def _draw_human(scene, pts: np.ndarray, rgba: np.ndarray) -> None:
    """Capsule skeleton + head sphere into the MuJoCo scene (not a second robot)."""
    pts = np.asarray(pts, dtype=np.float64)
    torso = {0, 1, 2, 3, 4}

    def _geom():
        if scene.ngeom >= scene.maxgeom:
            return None
        i = scene.ngeom
        scene.ngeom = i + 1
        return scene.geoms[i]

    for j, parent in enumerate(SOMA_PARENT):
        if parent < 0:
            continue
        g = _geom()
        if g is None:
            return
        radius = 0.055 if parent in torso and j in torso else (0.02 if j in (10, 11, 16, 17) else 0.038)
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, pts[parent], pts[j])
    g = _geom()
    if g is None:
        return
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.09, 0.0, 0.0]), pts[SOMA_HEAD], np.eye(3).ravel(), rgba,
    )


def _ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise SystemExit("ffmpeg not on PATH (and imageio-ffmpeg is missing)") from exc


def _mat_to_quat(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1).astype(np.float64))
    return q


if __name__ == "__main__":
    main()
