#!/usr/bin/env python
"""lerobot-train, with the frames of one task drawn at a fixed share of every training epoch.

    python scripts/train_task_fraction.py --task_fraction=1:0.10 <lerobot-train args>

`--task_fraction=<task_index>:<fraction>`: the training frames of that task (`meta/tasks.parquet`) make up
`fraction` of each epoch, a fresh random subset of them every epoch (src/aiku_hands/sampling/task_fraction.py);
every frame of the other tasks is still seen once per epoch. Only the training sampler changes: the dataset, the
episode split, the normalization statistics, the held-out loader and the checkpoint format are those of plain
lerobot-train, so `sim/act_policy_server.py` loads the checkpoint unchanged.

`--head_boost=<rows>:<share>` (optional): `share` of the draws of the tasks named in no group start in the first `rows`
frames of an episode instead of anywhere in it.
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import logging
from pathlib import Path

_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # aiku_hands, also when it is not pip-installed

FLAG = "--task_fraction="
HEAD = "--head_boost="


def main() -> None:
    values = [a[len(FLAG):] for a in _sys.argv[1:] if a.startswith(FLAG)]
    if len(values) != 1:
        raise SystemExit(f"{FLAG}<task_index>:<fraction> is required once")
    # "<i>:<f>" or "<i>+<j>+...:<f>" (2026-12-11, L050 round 2: several tasks share one fraction, e.g. human demos + the
    # policy's own steps = IWR's non-intervention set). Several groups at fixed shares, the rest of the tasks taking what is
    # left: "<i>:<f>;<j>+<k>:<g>" (GroupFractionSampler).
    specs = [([int(x) for x in g.split(":")[0].split("+")], float(g.split(":")[1])) for g in values[0].split(";") if g]
    task_ids, fraction = specs[0]
    head = [a[len(HEAD):] for a in _sys.argv[1:] if a.startswith(HEAD)]
    if len(head) > 1:
        raise SystemExit(f"{HEAD}<rows>:<share> goes once")
    head_rows, head_share = (int(head[0].split(":")[0]), float(head[0].split(":")[1])) if head else (0, 0.0)
    _sys.argv = [a for a in _sys.argv if not a.startswith((FLAG, HEAD))]

    import lerobot.scripts.lerobot_train as lerobot_train
    from aiku_hands.sampling.task_fraction import GroupFractionSampler, TaskFractionSampler

    make_dataloaders = lerobot_train.make_dataloaders

    def make_dataloaders_with_fraction(cfg, dataset, eval_dataset, step, parallel_dims):
        tasks = dataset.meta.tasks

        def episodes_of(ids):
            names = set(tasks.index[tasks["task_index"].isin(ids)])
            if len(names) != len(set(ids)):
                raise ValueError(f"{FLAG} names tasks {ids}, the dataset has {tasks['task_index'].tolist()}")
            return [i for i, t in enumerate(dataset.meta.episodes["tasks"]) if names & set(t)]

        target = episodes_of(task_ids)
        task_index = "+".join(map(str, task_ids))
        groups = [(episodes_of(ids), f) for ids, f in specs]
        default_sampler, built = lerobot_train.EpisodeAwareSampler, []

        def sampler(*args, **kwargs):  # make_dataloaders builds the training sampler first
            if built:
                s = default_sampler(*args, **kwargs)
            elif len(groups) > 1:
                s = GroupFractionSampler(*args, groups=groups, head_rows=head_rows, head_share=head_share, **kwargs)
            else:
                s = TaskFractionSampler(*args, target_episodes=target, fraction=fraction, head_rows=head_rows, head_share=head_share, **kwargs)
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
        if len(groups) > 1:
            logging.info(f"{FLAG}: groups {values[0]} -> " + ", ".join(
                f"{len(p)} training frames drawn {n} times per epoch ({n / len(s):.4f})" for p, n in zip(s._group_pos, s.n_group))
                + f"; other tasks {len(s._rest_pos)} frames, "
                + (f"{s.n_head_per_epoch} draws from the {len(s._head_pos)} frames in the first {head_rows} rows of an episode, the rest from all" if head else "all every epoch")
                + f" ({len(s._rest_pos) / len(s):.4f}), epoch {len(s)}")
            return loaders
        logging.info(f"{FLAG}: task {task_index} ({len(target)} episodes, {len(s._target_pos)} training frames, natural "
                     f"share {s.natural_fraction:.4f}) -> {s.n_target_per_epoch} of {len(s)} frames per epoch "
                     f"({s.n_target_per_epoch / len(s):.4f}); other tasks {len(s._other_pos)} frames, "
                     + (f"{s.n_head_per_epoch} draws from the {len(s._head_pos)} frames in the first {head_rows} rows of an episode, the rest from all" if head else "all every epoch"))
        return loaders

    lerobot_train.make_dataloaders = make_dataloaders_with_fraction
    lerobot_train.main()


if __name__ == "__main__":
    main()
