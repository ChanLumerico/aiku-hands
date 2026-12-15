#!/usr/bin/env python
"""lerobot-train for the goal-conditioned ACT (src/aiku_hands/policies/goal_act).

    python scripts/build_goal_targets.py --root <dataset root> --out <targets.npz>          (once, CPU)
    python scripts/train_goal_act.py --policy.type=goal_act --policy.goal_targets=<targets.npz> <lerobot-train args>

Importing the package registers the policy type `goal_act`; lerobot then finds the policy and its processors by naming
convention. `--policy.goal_zero=true` trains the control arm (same head and loss, zeroed goal token).
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

from pathlib import Path

_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # aiku_hands, also when it is not pip-installed


def main() -> None:
    import aiku_hands.policies.goal_act  # noqa: F401  (registers the policy type)
    import lerobot.scripts.lerobot_train as lerobot_train

    lerobot_train.main()


if __name__ == "__main__":
    main()
