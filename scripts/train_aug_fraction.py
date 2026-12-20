#!/usr/bin/env python
"""lerobot-train with both `--aug_image_keys=` (scripts/train_aug_image_keys.py) and `--task_fraction=`
(scripts/train_task_fraction.py).

    python scripts/train_aug_fraction.py --aug_image_keys=observation.images.front --task_fraction=0:0.5 <lerobot-train args>

The two wrappers patch different parts of `lerobot.scripts.lerobot_train` (`_make_image_augmentation` and
`make_dataloaders`) and then call its `main()`. This script runs the augmentation wrapper with `main()` replaced by
the task-fraction wrapper, which restores the real `main()` before calling it, so both patches are in place for
one training run. Nothing else changes.
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

from pathlib import Path

_sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_aug_image_keys  # noqa: E402
import train_task_fraction  # noqa: E402


def main() -> None:
    import lerobot.scripts.lerobot_train as lerobot_train

    train = lerobot_train.main

    def fraction_then_train() -> None:
        lerobot_train.main = train
        train_task_fraction.main()  # patches make_dataloaders, then calls the real main()

    lerobot_train.main = fraction_then_train
    train_aug_image_keys.main()  # patches the augmentation step, then calls fraction_then_train()


if __name__ == "__main__":
    main()
