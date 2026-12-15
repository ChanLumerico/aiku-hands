"""scripts/train_aug_chunk_weight.py: both patches are in place, once each, when the real lerobot_train.main() runs."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("lerobot")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_both_patches_reach_the_training_run(monkeypatch):
    import lerobot.scripts.lerobot_train as lerobot_train
    from lerobot.policies.act.modeling_act import ACTPolicy

    import train_aug_chunk_weight

    forward, make_step, seen = ACTPolicy.forward, lerobot_train._make_image_augmentation, []

    def real_main():
        seen.append((ACTPolicy.forward is not forward, lerobot_train._make_image_augmentation is not make_step, list(sys.argv[1:])))

    monkeypatch.setattr(ACTPolicy, "forward", forward)
    monkeypatch.setattr(lerobot_train, "_make_image_augmentation", make_step)
    monkeypatch.setattr(lerobot_train, "main", real_main)
    monkeypatch.setattr(sys, "argv", ["x", "--aug_image_keys=observation.images.front", "--chunk_weight=25:0", "--steps=1"])
    train_aug_chunk_weight.main()
    assert seen == [(True, True, ["--steps=1"])]  # one run, both patched, only lerobot's own flags left
