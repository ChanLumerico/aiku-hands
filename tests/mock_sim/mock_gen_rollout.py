"""Mock of sim/gen_rollout.py for `sim/gen.py run --mock`: same CLI, same loop (sim/gen_core.py), same judge (compiled from
sim/leisaac_act_rollout.py), only the env is tests/mock_sim/mock_world.py instead of Isaac Sim. Needs numpy, torch, ffmpeg.

MOCK_GEN_FAIL_K=<k>: raise in episode k (crash / resume test).
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import argparse
import contextlib
import os
import platform
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1] / "sim"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SIM))
import gen_core  # noqa: E402
from mock_world import World  # noqa: E402
from progress import Progress  # noqa: E402


class MockAdapter:
    def __init__(self, episode_length_s: float):
        self.env = World(episode_length_s)
        self.helpers = gen_core.load_rollout_helpers()
        self.max_episode_length = self.env.max_episode_length
        self.fail_k = int(os.environ.get("MOCK_GEN_FAIL_K", "-1"))
        self.n_resets = 0

    def reset(self, seed, first: bool) -> None:
        self.env.reset(seed)
        self.n_resets += 1

    def step(self, action) -> tuple[bool, bool]:
        return self.env.step(np.asarray(action).reshape(6))

    def state(self) -> np.ndarray:
        return self.env.joints.astype(np.float32).copy()

    def images(self, cams) -> dict:
        im = self.env.images()
        return {c: im[c] for c in cams}

    def objects(self, placed) -> dict | None:
        if not getattr(placed, "ok", False):
            return None
        return {"oranges": np.stack([o.data.root_pos_w[0].numpy() for o in placed.oranges]),
                "plate": placed.plate.data.root_pos_w[0].numpy()}

    def convert(self, chunk) -> np.ndarray:
        return np.asarray(chunk, dtype=np.float32)  # the mock world takes lerobot units

    def inference(self):
        return contextlib.nullcontext()

    def is_running(self) -> bool:
        return True

    def versions(self) -> dict:
        return {"sim": "mock_world", "python": platform.python_version(), "numpy": np.__version__}


class FailingClient:
    """Raises at episode `fail_k` (crash test); otherwise the real bridge client."""

    def __init__(self, client, fail_k: int, start_k: int):
        self.c, self.fail_k, self.k = client, fail_k, start_k - 1
        self.info = client.info

    def reset(self):
        self.k += 1
        return self.c.reset()

    def call(self, msg):
        if self.k == self.fail_k and msg.get("cmd") == "infer":
            raise RuntimeError(f"MOCK_GEN_FAIL_K={self.fail_k}: simulated crash")
        return self.c.call(msg)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    gen_core.add_gen_args(ap)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--enable_cameras", action="store_true")
    a = ap.parse_args()
    gen_core.check_args(a)
    BridgeClient, pack, unpack = gen_core.bridge_modules()
    prog = Progress(a.progress, cond=a.cond)
    try:
        ad = MockAdapter(a.episode_length_s)
        client = BridgeClient(a.policy_host, a.policy_port)
        cl = FailingClient(client, ad.fail_k, a.start_k) if ad.fail_k >= 0 else client
        status = gen_core.run(ad, cl, a, prog, pack, unpack)
        client.close()
        return 0 if status in ("done", "disk_stop") else 1
    except Exception as e:
        prog.emit("error", msg=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2000:])
        raise
    finally:
        prog.close()


if __name__ == "__main__":
    sys.exit(main())
