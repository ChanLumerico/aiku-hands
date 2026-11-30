#!/usr/bin/env python3
"""Short local training run of a configs/train/*.yaml for contributors (no logging into experiments/).

    python scripts/smoke_train.py --config configs/train/<run_id>.yaml              # 200 steps, auto device
    python scripts/smoke_train.py --config ... --steps 500 --device cuda --root ~/datasets/cohab_orange
    python scripts/smoke_train.py --config ... --print                              # show the command only

Runs `lerobot-train` with the config's args, overriding steps / save / eval frequency, device and output dir
(runs/smoke/<run_id>-<stamp>/, gitignored). Use it to prove a proposal trains before opening a PR; the real
40k run and its JSONL logging are done by the maintainer with scripts/run_train.py.
Needs: Python 3.12, lerobot==0.7.0 with extras [dataset,training], the dataset (README §8.1).
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import argparse
import os
import shlex
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DROP = ("--steps=", "--save_freq=", "--eval_steps=", "--log_freq=", "--output_dir=", "--policy.device=",
        "--job_name=")


def pick_device(req: str) -> str:
    if req != "auto":
        return req
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--root", help="dataset root (overrides --dataset.root in the config)")
    ap.add_argument("--print", action="store_true", help="print the command and exit")
    a = ap.parse_args()

    try:
        import yaml
    except ImportError:
        _sys.exit("pip install pyyaml")
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    run_id = cfg["run_id"]
    args = [os.path.expandvars(os.path.expanduser(x)) for x in cfg["args"] if not x.startswith(DROP)]
    if a.root:
        args = [x for x in args if not x.startswith("--dataset.root=")] + [f"--dataset.root={os.path.expanduser(a.root)}"]
    out = REPO / "runs" / "smoke" / f"{run_id}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    eval_every = max(a.steps // 2, 1) if any(x.startswith("--dataset.eval_split=") for x in args) else 0
    args += [f"--steps={a.steps}", f"--save_freq={a.steps}", f"--log_freq={max(a.steps // 10, 1)}",
             f"--eval_steps={eval_every}", f"--output_dir={out}", f"--job_name=smoke_{run_id}",
             f"--policy.device={pick_device(a.device)}"]
    exe = shutil.which(cfg.get("entrypoint", "lerobot-train")) or cfg.get("entrypoint", "lerobot-train")
    cmd = [exe] + args
    print("$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    if a.print:
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.call(cmd, cwd=str(REPO), env=env)


if __name__ == "__main__":
    _sys.exit(main())
