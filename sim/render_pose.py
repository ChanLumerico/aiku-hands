"""Render the LeIsaac SO-101 at given joint values (lerobot units) — sim<->real joint correspondence check.

Runs in the **leisaac** conda env on the HANDS PC, from the repo (never inside ~/lerobot_ws/). GPU only; it never
talks to a real robot. For each pose it teleports the sim arm to the joint values (same lerobot->USD conversion
the policy rollout uses: leisaac.utils.robot_utils.convert_lerobot_action_to_leisaac), holds it for a few steps,
and saves one PNG grid: front + wrist (the policy cameras) and extra cameras added only here (a ring of --ring views
around the arm, az000 = in front of the robot, az090 = its right, az270 = its left, plus top_back) — pick the view that
matches a phone photo of the real arm.

    python -B sim/render_pose.py --headless --enable_cameras \
        --pose rest_sim=27.3,-99.7,96.6,67.5,30.6,9.0 --pose real1=2.4,-98.2,100,-97.3,-52.6,3.3

Order of values: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
(arm joints -100..100, gripper 0..100; the same units lerobot's so101_follower reports after calibration).
Writes <out_dir>/<name>.png and <out_dir>/poses.jsonl (commanded vs. reached values, degrees too).
"""

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse

from isaaclab.app import AppLauncher

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

parser = argparse.ArgumentParser(description="Render SO-101 poses in LeIsaac (no policy, no real robot).")
parser.add_argument("--task", type=str, default="LeIsaac-SO101-PickOrange-v0")
parser.add_argument("--pose", action="append", default=[],
                    help="NAME=pan,lift,elbow,wrist_flex,wrist_roll,gripper (lerobot units); repeatable")
parser.add_argument("--out_dir", type=str, default=None, help="default runs/pose_render/<timestamp>")
parser.add_argument("--hold_steps", type=int, default=20, help="env steps per pose (teleported every step)")
parser.add_argument("--ring", type=int, default=8, help="extra cameras evenly spaced around the arm")
parser.add_argument("--side_dist", type=float, default=0.75, help="ring cameras: horizontal distance (m)")
parser.add_argument("--side_height", type=float, default=0.35, help="ring cameras: height above the base (m)")
parser.add_argument("--tile", type=int, nargs=2, default=[427, 320], help="tile size W H in the output grid")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app


def _pin_leisaac_assets() -> None:
    """Same as sim/leisaac_act_rollout.py: LeIsaac resolves assets from the cwd's git root."""
    import importlib.util
    import os as _os
    from pathlib import Path as _P

    if _os.environ.get("LEISAAC_ASSETS_ROOT"):
        return
    spec = importlib.util.find_spec("leisaac")
    origin = spec.origin if spec and spec.origin else None
    if not origin:
        return
    root = _P(origin).resolve().parents[3] / "assets"
    if root.is_dir():
        _os.environ["LEISAAC_ASSETS_ROOT"] = str(root)


_pin_leisaac_assets()

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402

import gymnasium as gym  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from leisaac.utils.env_utils import get_task_type  # noqa: E402
from leisaac.utils.robot_utils import (  # noqa: E402
    convert_leisaac_action_to_lerobot,
    convert_lerobot_action_to_leisaac,
)

import leisaac  # noqa: F401,E402

try:
    import leisaac.tasks.pick_orange  # noqa: F401,E402
except ImportError:
    pass

KST = timezone(timedelta(hours=9))


def parse_pose(s: str):
    name, _, vals = s.partition("=")
    v = [float(x) for x in vals.split(",")]
    if not name or len(v) != 6:
        raise SystemExit(f"--pose needs NAME=6 comma-separated values, got {s!r}")
    return name.strip(), v


TARGET = (0.0, -0.10, 0.18)  # look-at point in the robot base frame (m): roughly the middle of the arm


def look_at_cam(name: str, pos) -> TiledCameraCfg:
    """Extra camera on the robot base frame (z up; the arm reaches toward -y, where the front camera sits).
    'world' convention = camera looks along its +x with z up; rotation = yaw about z, then pitch down about y."""
    dx, dy, dz = (TARGET[i] - pos[i] for i in range(3))
    yaw, pitch = math.atan2(dy, dx), math.atan2(-dz, math.hypot(dx, dy))
    c1, s1, c2, s2 = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    rot = (c1 * c2, -s1 * s2, c1 * s2, s1 * c2)  # q_z(yaw) * q_y(pitch), wxyz
    return TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/" + name + "_camera",
        offset=TiledCameraCfg.OffsetCfg(pos=tuple(pos), rot=rot, convention="world"),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0, horizontal_aperture=36.0,
                                         clipping_range=(0.01, 50.0), lock_camera=True),
        width=640, height=480, update_period=0.0,
    )


def extra_cams() -> dict:
    """Ring of views around the arm. Azimuth a: 0 = in front of the robot (where the policy's front camera is),
    90 = robot's right-hand side (+x), 270 = left-hand side (-x); plus one steep view from behind-above."""
    d, h = args_cli.side_dist, args_cli.side_height
    cams = {}
    for k in range(args_cli.ring):
        a = 360.0 * k / args_cli.ring
        r = math.radians(a)
        cams[f"az{int(round(a)):03d}"] = (TARGET[0] + d * math.sin(r), TARGET[1] - d * math.cos(r), h)
    cams["top_back"] = (TARGET[0], TARGET[1] + 0.35, 0.95)
    return cams


def label(img: np.ndarray, text: str) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 8 + 7 * len(text), 18], fill=(0, 0, 0))
        dr.text((4, 3), text, fill=(255, 255, 255))
        return np.asarray(im)
    except ImportError:
        return img


def resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    try:
        from PIL import Image
        return np.asarray(Image.fromarray(img).resize((w, h), Image.LANCZOS))
    except ImportError:
        import cv2
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def save_png(path: str, img: np.ndarray) -> None:
    try:
        from PIL import Image
        Image.fromarray(img).save(path)
    except ImportError:
        import cv2
        cv2.imwrite(path, img[:, :, ::-1])


def main():
    poses = [parse_pose(p) for p in args_cli.pose] or [("rest_sim", [27.3, -99.7, 96.6, 67.5, 30.6, 9.0])]
    out_dir = args_cli.out_dir or os.path.join(
        "runs", "pose_render", datetime.now(KST).strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    task_type = get_task_type(args_cli.task)
    env_cfg.use_teleop_device(task_type)
    env_cfg.recorders = None
    extras = extra_cams()
    for nm, pos in extras.items():
        setattr(env_cfg.scene, nm, look_at_cam(nm, pos))
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    robot = env.scene["robot"]
    names = list(robot.data.joint_names)
    order = [names.index(j) for j in JOINTS]
    print(f"[render] joint order in sim: {names}")

    env.reset()
    log = open(os.path.join(out_dir, "poses.jsonl"), "a", encoding="utf-8")
    for name, vals in poses:
        rad = convert_lerobot_action_to_leisaac(np.asarray([vals], dtype=np.float32))[0]  # policy order
        q = robot.data.joint_pos.clone()
        for i, k in enumerate(order):
            q[0, k] = float(rad[i])
        action = torch.as_tensor(np.asarray([rad]), dtype=torch.float32, device=env.device)
        with torch.inference_mode():
            for _ in range(args_cli.hold_steps):
                robot.write_joint_state_to_sim(q, torch.zeros_like(q))
                env.step(action)
        reached_rad = robot.data.joint_pos[0, order].detach().cpu().numpy()
        reached = convert_leisaac_action_to_lerobot(reached_rad[None].astype(np.float32))[0]
        tiles = []
        for cam in ["front", "wrist", *extras]:
            img = env.scene[cam].data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
            tiles.append(label(resize(img, *args_cli.tile), f"{name} | {cam}"))
        cols = 3
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.concatenate([np.concatenate(tiles[i:i + cols], axis=1) for i in range(0, len(tiles), cols)], axis=0)
        path = os.path.join(out_dir, f"{name}.png")
        save_png(path, grid)
        rec = {"ts": datetime.now(KST).isoformat(timespec="seconds"), "name": name, "task": args_cli.task,
               "joints": JOINTS, "commanded_lerobot": [round(v, 2) for v in vals],
               "commanded_deg": [round(math.degrees(float(r)), 2) for r in rad],
               "reached_lerobot": [round(float(v), 2) for v in reached],
               "reached_deg": [round(math.degrees(float(r)), 2) for r in reached_rad], "png": path,
               # world pose of every link (pos m, quat wxyz): lets one compute joint axes / directions offline
               "bodies": {b: [round(float(v), 5) for v in
                              torch.cat([robot.data.body_pos_w[0, i], robot.data.body_quat_w[0, i]]).tolist()]
                          for i, b in enumerate(robot.data.body_names)}}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(f"[render] {name}: cmd={rec['commanded_lerobot']} reached={rec['reached_lerobot']} -> {path}")
    log.close()
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
