#!/usr/bin/env python
"""lerobot-train with both `--aug_image_keys=` (scripts/train_aug_image_keys.py) and `--chunk_weight=`
(scripts/train_chunk_weight.py).

    python scripts/train_aug_chunk_weight.py --aug_image_keys=observation.images.front --chunk_weight=25:0 <lerobot-train args>

The two wrappers patch different things (`lerobot_train._make_image_augmentation` and `ACTPolicy.forward`) and then
call `lerobot_train.main()`. As in scripts/train_aug_fraction.py, the augmentation wrapper runs with `main()` replaced
by the chunk-weight wrapper, which restores the real `main()` before calling it, so both patches are in place for one
training run. Nothing else changes.
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

from pathlib import Path

_sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_aug_image_keys  # noqa: E402
import train_chunk_weight  # noqa: E402


def main() -> None:
    import lerobot.scripts.lerobot_train as lerobot_train

    train = lerobot_train.main

    def weight_then_train() -> None:
        lerobot_train.main = train
        train_chunk_weight.main()  # patches ACTPolicy.forward, then calls the real main()

    lerobot_train.main = weight_then_train
    train_aug_image_keys.main()  # patches the augmentation step, then calls weight_then_train()


if __name__ == "__main__":
    main()
