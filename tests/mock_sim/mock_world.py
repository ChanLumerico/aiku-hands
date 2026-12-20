"""A tiny deterministic stand-in for the LeIsaac pick-orange scene, for pipeline tests only (no physics, no Isaac).

Joints follow commands at a capped rate; the grasp point is the repo's forward kinematics (takeover.Kinematics), so the
real Stall / HeldStill rules see consistent geometry. An orange is held when the gripper closes near it (the jaw then
cannot close below 28: the takeover rules read that residual as "something held") and dropped where the gripper opens.
The scene exposes what sim/leisaac_act_rollout.py's PlacedCounter / ProtocolJudge read (rigid objects named orange* /
plate*, robot bodies gripper / jaw), so the evaluation's judge runs unchanged on it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from aiku_hands.inference.takeover import Kinematics  # noqa: E402

REST = [27.3, -99.7, 96.6, 67.5, 30.6, 9.0]  # the evaluation's warmup pose (folded)
POSES = {  # lerobot units; grasp points >= 9 cm apart (computed with Kinematics)
    "o0": [-20, 10, 10, 60, 0, 45], "o1": [0, 20, 0, 60, 0, 45], "o2": [20, 10, 10, 60, 0, 45],
    "plate": [50, -10, 30, 60, 0, 45], "stuck": [-40, -20, 40, 60, 0, 45], "hold": [-5, -30, 50, 60, 0, 5],
    "rest": REST,
}
H, W = 480, 640
JOINT_RATE, GRIP_RATE, JAW_MIN_HELD, GRAB_M = 4.0, 6.0, 28.0, 0.04

_KIN = None


def kin() -> Kinematics:
    global _KIN
    if _KIN is None:
        _KIN = Kinematics()
    return _KIN


def tip(joints) -> np.ndarray:
    return kin().tip(np.asarray(joints, dtype=float))[0]


class _Data:
    def __init__(self, xyz):
        import torch

        self.root_pos_w = torch.tensor(np.asarray(xyz, dtype=np.float32)).reshape(1, 3)


class _Obj:
    def __init__(self, xyz):
        self.data = _Data(xyz)

    def set(self, xyz) -> None:
        import torch

        self.data.root_pos_w = torch.tensor(np.asarray(xyz, dtype=np.float32)).reshape(1, 3)


class _RobotData:
    body_names = ["base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "jaw"]

    def __init__(self):
        import torch

        self.body_pos_w = torch.zeros(1, len(self.body_names), 3)


class _Robot:
    def __init__(self):
        self.data = _RobotData()


class _Scene:
    def __init__(self, n_oranges: int):
        self.rigid_objects = {f"Orange{i:03d}": _Obj([0, 0, 0]) for i in range(n_oranges)}
        self.rigid_objects["Plate"] = _Obj([0, 0, 0])
        self.robot = _Robot()

    def __getitem__(self, key):
        if key == "robot":
            return self.robot
        raise KeyError(key)


class _Cfg:
    dynamic_reset_gripper_effort_limit = False


class World:
    """The fake env: `scene` for the judge, joints / oranges for the adapter. Units: lerobot (joints), m (positions)."""

    device = "cpu"

    def __init__(self, episode_length_s: float = 60.0, n_oranges: int = 3):
        self.scene, self.cfg = _Scene(n_oranges), _Cfg()
        self.max_episode_length = int(round(episode_length_s * 60))
        self.oranges = [o for k, o in self.scene.rigid_objects.items() if "orange" in k.lower()]
        self.plate = self.scene.rigid_objects["Plate"]
        self.rng = np.random.default_rng(0)
        self.reset(None)

    def reset(self, seed: int | None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.joints = np.zeros(6)  # LeIsaac resets to all-zero joints (out of distribution; hence the warmup)
        self.holding = None
        self.t = 0
        jitter = lambda: np.r_[self.rng.uniform(-0.01, 0.01, 2), 0.0]  # noqa: E731
        for o, name in zip(self.oranges, ("o0", "o1", "o2")):
            o.set(tip(POSES[name]) + jitter())
        self.plate.set(tip(POSES["plate"]))
        self._sync_robot()

    def _sync_robot(self) -> None:
        import torch

        p = tip(self.joints)
        bodies = np.zeros((len(_RobotData.body_names), 3), dtype=np.float32)
        bodies[:] = p
        bodies[-2] = p + [0.0, 0.01, 0.0]
        bodies[-1] = p - [0.0, 0.01, 0.0]
        self.scene.robot.data.body_pos_w = torch.tensor(bodies).reshape(1, -1, 3)

    def step(self, cmd) -> tuple[bool, bool]:
        """cmd: (6,) lerobot units. Returns (terminated, timed_out); auto-resets on timeout like Isaac Lab."""
        cmd = np.asarray(cmd, dtype=float).reshape(6)
        self.joints[:5] += np.clip(cmd[:5] - self.joints[:5], -JOINT_RATE, JOINT_RATE)
        g = max(cmd[5], JAW_MIN_HELD) if self.holding is not None else cmd[5]
        self.joints[5] += np.clip(g - self.joints[5], -GRIP_RATE, GRIP_RATE)
        p = tip(self.joints)
        if self.holding is None and cmd[5] <= 20 and self.joints[5] <= 32:
            free = [o for o in self.oranges if np.linalg.norm(o.data.root_pos_w[0].numpy() - p) < GRAB_M]
            if free:
                self.holding = free[0]
        if self.holding is not None:
            if cmd[5] >= 38:
                self.holding = None  # dropped where it is
            else:
                self.holding.set(p)
        self._sync_robot()
        self.t += 1
        if self.t >= self.max_episode_length:
            self.reset(None)
            return False, True
        return False, False

    def images(self) -> dict:
        """Cheap synthetic frames whose content follows the scene (front: oranges + grasp point; wrist: gripper)."""
        front = np.full((H, W, 3), 90, np.uint8)
        front[:, :, 2] = 120

        def dot(img, xy, color, r=8):
            u = int(np.clip((xy[1] + 0.6) / 0.4 * W, r, W - r - 1))
            v = int(np.clip((xy[0] - 1.9) / 0.6 * H, r, H - r - 1))
            img[v - r: v + r, u - r: u + r] = color

        dot(front, self.plate.data.root_pos_w[0].numpy(), (230, 230, 230), 20)
        for o in self.oranges:
            dot(front, o.data.root_pos_w[0].numpy(), (255, 140, 0))
        dot(front, tip(self.joints), (30, 30, 30), 5)
        wrist = np.full((H, W, 3), int(np.clip(self.joints[5] * 2.5, 0, 255)), np.uint8)
        wrist[:, :, 1] = 80
        return {"front": front, "wrist": wrist}
