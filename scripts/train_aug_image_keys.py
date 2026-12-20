#!/usr/bin/env python
"""lerobot-train, with the device-side image augmentation limited to chosen cameras.

    python scripts/train_aug_image_keys.py --aug_image_keys=observation.images.front <lerobot-train args>

lerobot 0.7.0 augments every RGB camera with the same `--dataset.image_transforms.*` settings:
`lerobot_train._make_image_augmentation` hands all camera keys to `ImageAugmentationProcessorStep`. This wrapper
keeps that step and only narrows its `image_keys`. Everything else is plain lerobot-train: the step runs on
training batches before the policy preprocessor, held-out batches never pass through it, and the checkpoint
(policy + processors) is the same as without augmentation, so `sim/act_policy_server.py` loads it unchanged.

Needs `--dataset.image_transforms.enable=true --dataset.image_transforms.backend=gpu` ("gpu" means the policy
device, so MPS too). With the "dataloader" backend lerobot builds no such step and this script stops.
It also makes the transform type `RandomAffineReflect` (src/aiku_hands/transforms/affine_reflect.py) available to
`--dataset.image_transforms.tfs`.
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

from pathlib import Path

_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # aiku_hands, also when it is not pip-installed

FLAG = "--aug_image_keys="


def main() -> None:
    keys = [k for a in _sys.argv[1:] if a.startswith(FLAG) for k in a[len(FLAG):].split(",") if k]
    if not keys:
        raise SystemExit(f"{FLAG}<camera key>[,<camera key>...] is required")
    _sys.argv = [a for a in _sys.argv if not a.startswith(FLAG)]

    import lerobot.scripts.lerobot_train as lerobot_train
    from aiku_hands.transforms.affine_reflect import register

    register()
    make_step = lerobot_train._make_image_augmentation

    def make_step_for_keys(cfg, dataset, device, process_index):
        step = make_step(cfg, dataset, device, process_index)
        if step is None:
            raise ValueError(f"{FLAG} needs --dataset.image_transforms.enable=true and .backend=gpu")
        unknown = sorted(set(keys) - set(step.image_keys))
        if unknown:
            raise ValueError(f"{FLAG} names cameras the dataset does not have: {unknown} (has {step.image_keys})")
        step.image_keys = keys
        return step

    lerobot_train._make_image_augmentation = make_step_for_keys
    lerobot_train.main()


if __name__ == "__main__":
    main()
