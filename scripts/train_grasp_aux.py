#!/usr/bin/env python
"""lerobot-train, with a grasp-point auxiliary term added to ACT's loss while training.

    python scripts/train_grasp_aux.py --grasp_aux=0.1 <lerobot-train args>

`--grasp_aux=<weight>`: at the first gripper close inside the executed 25 steps of a chunk, add weight x (horizontal
distance between the grasp point under the predicted and the demonstrated joint targets) / 5 cm
(src/aiku_hands/losses/grasp_point.py; SO-101 forward kinematics constants in src/aiku_hands/losses/so101_fk.json).
Actions are un-normalized with the dataset's meta/stats.json (`--dataset.root`), the statistics lerobot-train
normalizes with. The data, the held-out eval_loss and the checkpoint format are those of plain lerobot-train, so
`sim/act_policy_server.py` loads the checkpoint unchanged.
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import json
from pathlib import Path

_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # aiku_hands, also when it is not pip-installed

FLAG = "--grasp_aux="


def main() -> None:
    values = [a[len(FLAG):] for a in _sys.argv[1:] if a.startswith(FLAG)]
    if len(values) != 1:
        raise SystemExit(f"{FLAG}<weight> is required once")
    weight = float(values[0])
    _sys.argv = [a for a in _sys.argv if not a.startswith(FLAG)]
    roots = [a.split("=", 1)[1] for a in _sys.argv[1:] if a.startswith("--dataset.root=")]
    if len(roots) != 1:
        raise SystemExit(f"{FLAG} needs --dataset.root=<local dataset> (for meta/stats.json)")
    stats = json.loads((Path(roots[0]) / "meta" / "stats.json").read_text(encoding="utf-8"))

    import torch
    import lerobot.scripts.lerobot_train as lerobot_train
    from lerobot.policies.act.modeling_act import ACTPolicy

    from aiku_hands.losses.grasp_point import SO101GraspPoint, make_grasp_aux_forward

    t = lambda key, field: torch.tensor(stats[key][field], dtype=torch.float32)  # noqa: E731
    ACTPolicy.forward = make_grasp_aux_forward(
        ACTPolicy.forward, weight, SO101GraspPoint(), t("action", "mean"), t("action", "std"))
    print(f"{FLAG}: training adds {weight} x grasp-point xy distance / 5 cm at the first open -> close of the targets in offsets < 25; "
          f"eval_loss unweighted", flush=True)
    lerobot_train.main()


if __name__ == "__main__":
    main()
