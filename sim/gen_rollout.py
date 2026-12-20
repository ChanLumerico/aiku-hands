"""Distillation-data rollouts in LeIsaac (Isaac Sim 5.1 / Isaac Lab 2.3 / LeIsaac 0.4.0): every sim step recorded.

Runs in the **leisaac** conda env on the HANDS PC, from the repo (never inside ~/lerobot_ws/), launched by sim/gen.py.
The teacher runs in a separate process (sim/teacher_server.py, lerobot 0.7.0 env). The episode loop and the judge are
sim/gen_core.py, which compiles the evaluation's own judge from sim/leisaac_act_rollout.py (unchanged); this file only
adapts the Isaac Lab env to it, exactly as sim/leisaac_act_rollout.py drives it:
  * env built the same way (parse_env_cfg, so101leader teleop device, recorders off, env_cfg.seed, episode_length_s)
  * observation: joint_pos -> lerobot units, camera tensors -> uint8 HWC; commands converted per chunk
  * dynamic gripper effort limit before every env.step, resets inside torch.inference_mode except the first,
    the policy phase inside torch.inference_mode, warmup outside (as in the evaluation)
seed_mode per_episode: env.reset(seed=seed_base + k) before episode k (Isaac Lab seeds replicator + torch/numpy/random,
then runs the reset events), so one episode can be regenerated from its seed.
"""

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

from isaaclab.app import AppLauncher  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_core  # noqa: E402

parser = argparse.ArgumentParser(description="Distillation-data rollouts (every sim step) in LeIsaac.")
gen_core.add_gen_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
gen_core.check_args(args_cli)

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

HELPERS = gen_core.load_rollout_helpers()
HELPERS["_pin_leisaac_assets"]()

import platform  # noqa: E402
import traceback  # noqa: E402
from importlib import metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from leisaac.utils.env_utils import dynamic_reset_gripper_effort_limit_sim, get_task_type  # noqa: E402
from leisaac.utils.robot_utils import (  # noqa: E402
    convert_leisaac_action_to_lerobot,
    convert_lerobot_action_to_leisaac,
)

import leisaac  # noqa: F401,E402

try:  # registers LeIsaac-SO101-PickOrange-v0 (CLAUDE.md §2.2: needed before gym.make)
    import leisaac.tasks.pick_orange  # noqa: F401,E402
except ImportError:
    pass

from progress import Progress  # noqa: E402

to_numpy = HELPERS["to_numpy"]


class IsaacAdapter:
    def __init__(self, a):
        env_cfg = parse_env_cfg(a.task, device=a.device, num_envs=1)
        self.task_type = get_task_type(a.task)
        if self.task_type != "so101leader":
            raise ValueError(f"only single-arm so101leader tasks supported, got {self.task_type}")
        env_cfg.use_teleop_device(self.task_type)
        env_cfg.seed = a.seed if a.seed_mode == "stream" else a.seed_base
        env_cfg.episode_length_s = a.episode_length_s
        env_cfg.recorders = None
        self.env: ManagerBasedRLEnv = gym.make(a.task, cfg=env_cfg).unwrapped
        self.helpers = HELPERS
        self.max_episode_length = int(getattr(self.env, "max_episode_length", round(a.episode_length_s * 60)))
        self.obs = None

    def reset(self, seed, first: bool) -> None:
        # the evaluation: first reset plain, later ones inside inference mode (same context as Isaac Lab's auto-reset)
        ctx = torch.inference_mode() if not first else _null()
        with ctx:
            self.obs, _ = self.env.reset(seed=seed) if seed is not None else self.env.reset()

    def step(self, action) -> tuple[bool, bool]:
        if self.env.cfg.dynamic_reset_gripper_effort_limit:
            dynamic_reset_gripper_effort_limit_sim(self.env, self.task_type)
        self.obs, _, terminated, time_outs, _ = self.env.step(action)
        return bool(terminated[0]), bool(time_outs[0])

    def state(self) -> np.ndarray:
        return to_numpy(convert_leisaac_action_to_lerobot(self.obs["policy"]["joint_pos"])[0]).astype(np.float32)

    def images(self, cams) -> dict:
        return {c: to_numpy(self.obs["policy"][c])[0].astype(np.uint8) for c in cams}

    def objects(self, placed) -> dict | None:
        if not getattr(placed, "ok", False):
            return None
        return {"oranges": np.stack([to_numpy(o.data.root_pos_w[0]) for o in placed.oranges]),
                "plate": to_numpy(placed.plate.data.root_pos_w[0])}

    def convert(self, chunk):
        return torch.from_numpy(convert_lerobot_action_to_leisaac(np.asarray(chunk, dtype=np.float32))).float().to(self.env.device)

    def inference(self):
        return torch.inference_mode()

    def is_running(self) -> bool:
        return simulation_app.is_running()

    def versions(self) -> dict:
        def v(pkg):
            try:
                return metadata.version(pkg)
            except Exception:
                return None
        return {"python": platform.python_version(), "isaacsim": v("isaacsim"), "isaaclab": v("isaaclab"),
                "leisaac": v("leisaac"), "torch": torch.__version__, "numpy": np.__version__,
                "gymnasium": v("gymnasium"), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def main(prog: Progress) -> int:
    BridgeClient, pack, unpack = gen_core.bridge_modules()
    ad = IsaacAdapter(args_cli)
    client = BridgeClient(args_cli.policy_host, args_cli.policy_port)
    print(f"[bridge] connected: {client.info}")
    status = gen_core.run(ad, client, args_cli, prog, pack, unpack)
    client.close()
    ad.env.close()
    return 0 if status in ("done", "disk_stop") else 1


if __name__ == "__main__":
    _prog = Progress(args_cli.progress, cond=args_cli.cond)
    rc = 1
    try:
        rc = main(_prog)
    except Exception as e:
        _prog.emit("error", msg=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2000:])
        raise
    finally:
        _prog.close()
        simulation_app.close()
    sys.exit(rc)
