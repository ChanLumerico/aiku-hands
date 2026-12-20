"""Scripted fake policies for `sim/teacher_server.py --mock` (pipeline tests): they answer like sim/act_policy_server.py
ActServer (info, image_keys, reset, infer -> (chunk_size, 6) lerobot units) so the real takeover.Takeover rules run.

main cycles through three episode modes so that every rule of the teacher fires somewhere:
  normal  pick o0, o1, o2 onto the plate, go to rest            -> protocol success (then "folded" in post-success)
  stall   park at `stuck` with the gripper open                 -> Stall "open" -> other takes over, hands back
  held    pick o0 and hold it still at `hold`                   -> HeldStill release, later Stall "idle"
other   picks the oranges in turn and puts them on the plate (one per takeover).
"""

from __future__ import annotations

import numpy as np
from mock_world import POSES

MODES = ("normal", "stall", "held")


def _script(role: str, mode: str) -> list:
    if role == "other":
        out = []
        for o in ("o0", "o1", "o2") * 4:
            out += [(o, 45, 2), (o, 5, 1), ("plate", 5, 2), ("plate", 45, 2)]
        return out
    if mode == "stall":
        return [("stuck", 45, 10**6)]
    if mode == "held":
        return [("o0", 45, 2), ("o0", 5, 1), ("hold", 5, 10**6)]
    out = []
    for o in ("o0", "o1", "o2"):
        out += [(o, 45, 2), (o, 5, 1), ("plate", 5, 2), ("plate", 45, 1)]
    return out + [("rest", 9, 10**6)]


class FakePolicy:
    def __init__(self, role: str, chunk_size: int = 50):
        self.role, self.chunk_size = role, chunk_size
        self.image_keys = ["observation.images.front", "observation.images.wrist"]
        self.info = {"protocol": 1, "ckpt": f"mock://{role}", "lerobot": "mock", "device": "cpu",
                     "image_keys": self.image_keys, "chunk_size": chunk_size, "n_action_steps": 25, "state_dim": 6,
                     "temporal_ensemble": None, "mode": "chunk"}
        self.episode = -2  # Takeover.reset() runs once more before the first episode -> it plays MODES[0]
        self.reset()

    def reset(self) -> None:
        self.episode += 1
        self.mode = MODES[self.episode % len(MODES)]
        self.plan = [(name, grip) for name, grip, n in _script(self.role, self.mode) for _ in range(min(n, 400))]
        self.k = 0

    def infer(self, state: np.ndarray, images: dict) -> np.ndarray:
        for key in self.image_keys:
            cam = key.split(".")[-1]
            if images[cam].shape != (480, 640, 3):
                raise ValueError(f"{cam}: expected HWC (480, 640, 3), got {images[cam].shape}")
        name, grip = self.plan[min(self.k, len(self.plan) - 1)]
        self.k += 1
        target = np.asarray(POSES[name], dtype=np.float32).copy()
        target[5] = grip
        state = np.asarray(state, dtype=np.float32).reshape(6)
        ramp = np.minimum(1.0, (np.arange(self.chunk_size) + 1) / 8.0)[:, None]
        chunk = state[None, :] + (target - state)[None, :] * ramp
        chunk[:, 5] = grip
        return chunk.astype(np.float32)
