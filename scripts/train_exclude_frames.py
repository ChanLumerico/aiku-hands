#!/usr/bin/env python
"""lerobot-train, with listed frame ranges never used as the observation of a training sample.

    python scripts/train_exclude_frames.py --exclude_frames=11:16-231,33:789-996 <lerobot-train args>

`--exclude_frames=<episode>:<first>-<end>[,...]`: frames `first` .. `end - 1` of that episode (counted from the
episode start) are left out of every training epoch (src/aiku_hands/sampling/exclude_frames.py). Only the training
sampler changes: the dataset, the episode split, the normalization statistics, the held-out loader and the checkpoint
format are those of plain lerobot-train, so `sim/act_policy_server.py` loads the checkpoint unchanged.
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import logging
from pathlib import Path

_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # aiku_hands, also when it is not pip-installed

FLAG = "--exclude_frames="


def main() -> None:
    values = [a[len(FLAG):] for a in _sys.argv[1:] if a.startswith(FLAG)]
    if len(values) != 1:
        raise SystemExit(f"{FLAG}<episode>:<first>-<end>[,...] is required once")
    _sys.argv = [a for a in _sys.argv if not a.startswith(FLAG)]

    import lerobot.scripts.lerobot_train as lerobot_train
    from aiku_hands.sampling.exclude_frames import ExcludeFramesSampler, parse_ranges

    ranges = parse_ranges(values[0])
    make_dataloaders = lerobot_train.make_dataloaders

    def make_dataloaders_without_frames(cfg, dataset, eval_dataset, step, parallel_dims):
        default_sampler, built = lerobot_train.EpisodeAwareSampler, []

        def sampler(*args, **kwargs):  # make_dataloaders builds the training sampler first
            s = default_sampler(*args, **kwargs) if built else ExcludeFramesSampler(*args, exclude=ranges, **kwargs)
            built.append(s)
            return s

        lerobot_train.EpisodeAwareSampler = sampler
        try:
            loaders = make_dataloaders(cfg, dataset, eval_dataset, step, parallel_dims)
        finally:
            lerobot_train.EpisodeAwareSampler = default_sampler
        if not built:
            raise ValueError(f"{FLAG} needs a map-style dataset (not --dataset.streaming)")
        s = built[0]
        logging.info(f"{FLAG}: {len(ranges)} ranges, {s.n_excluded} training frames left out, {len(s)} frames per epoch")
        return loaders

    lerobot_train.make_dataloaders = make_dataloaders_without_frames
    lerobot_train.main()


if __name__ == "__main__":
    main()
