"""Training sampler that gives the frames of one task a fixed share of every epoch.

lerobot 0.7.0 trains map-style datasets with `EpisodeAwareSampler`: each epoch is one permutation of all training
frames, so a task is drawn in proportion to its frame count. `TaskFractionSampler` keeps that for the other tasks
(each of their frames once per epoch) and replaces the chosen task's frames by a random subset of them, drawn
without repetition and fresh every epoch, sized so that the task makes up `fraction` of the epoch. The whole
epoch is then shuffled. Only lowering a task's share is supported (no frame is repeated inside an epoch).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import torch
from lerobot.datasets.sampler import EpisodeAwareSampler


class TaskFractionSampler(EpisodeAwareSampler):
    def __init__(self, dataset_from_indices, dataset_to_indices, *, target_episodes: Sequence[int], fraction: float,
                 **kwargs):
        """`target_episodes`: episode indices of the task whose share is set; `fraction`: that share, in (0, natural share).

        The other arguments are those of `EpisodeAwareSampler` (episode boundaries, episodes to use, dropped frames,
        seed, absolute -> relative index map). Epochs are always shuffled.
        """
        super().__init__(dataset_from_indices, dataset_to_indices, **{**kwargs, "shuffle": True})
        lengths = np.diff(self._cum_lengths, prepend=0)
        absolute = np.concatenate([np.arange(s, s + n) for s, n in zip(self._starts, lengths)])  # position -> frame
        from_i, to_i = np.asarray(dataset_from_indices), np.asarray(dataset_to_indices)
        in_target = np.zeros(int(to_i.max()), dtype=bool)
        for e in target_episodes:
            in_target[from_i[e]:to_i[e]] = True
        self._target_pos = np.flatnonzero(in_target[absolute])
        self._other_pos = np.flatnonzero(~in_target[absolute])
        natural = len(self._target_pos) / self._num_frames
        if not 0 < fraction < natural:
            raise ValueError(f"fraction must be in (0, {natural:.4f}) (the task's natural share), got {fraction}")
        self.fraction = fraction
        self.natural_fraction = natural
        self.n_target_per_epoch = round(len(self._other_pos) * fraction / (1 - fraction))

    def _iter_epoch(self, epoch: int, start: int) -> Iterator[int]:
        g = self._epoch_generator(epoch)
        picked = self._target_pos[torch.randperm(len(self._target_pos), generator=g)[: self.n_target_per_epoch].numpy()]
        positions = np.concatenate([self._other_pos, picked])
        order = positions[torch.randperm(len(positions), generator=g).numpy()]
        for k in order[start:]:
            yield self._frame_index(int(k))

    def __len__(self) -> int:
        return len(self._other_pos) + self.n_target_per_epoch


class GroupFractionSampler(EpisodeAwareSampler):
    """Several groups of episodes at fixed shares of every epoch (L050 round 2, 2026-12-11: e.g. human demos 25 %, the
    policy's own steps 25 %, interventions the remaining 50 %). The frames of the episodes in no group are all drawn once
    per epoch and make up the remaining share; each group contributes a fresh random draw of the size its share asks for,
    without repetition while the group has enough frames and with whole extra passes beyond that. The epoch is shuffled.
    """

    def __init__(self, dataset_from_indices, dataset_to_indices, *, groups: Sequence[tuple[Sequence[int], float]], **kwargs):
        """`groups`: (episode indices, share) pairs; the shares sum to less than 1. Other arguments as `EpisodeAwareSampler`."""
        super().__init__(dataset_from_indices, dataset_to_indices, **{**kwargs, "shuffle": True})
        lengths = np.diff(self._cum_lengths, prepend=0)
        absolute = np.concatenate([np.arange(s, s + n) for s, n in zip(self._starts, lengths)])  # position -> frame
        from_i, to_i = np.asarray(dataset_from_indices), np.asarray(dataset_to_indices)
        owner = np.full(int(to_i.max()), -1)
        for gi, (episodes, _) in enumerate(groups):
            for e in episodes:
                owner[from_i[e]:to_i[e]] = gi
        own = owner[absolute]
        self._group_pos = [np.flatnonzero(own == gi) for gi in range(len(groups))]
        self._rest_pos = np.flatnonzero(own == -1)
        self.fractions = [float(f) for _, f in groups]
        total = sum(self.fractions)
        if not 0 < total < 1 or min(self.fractions) <= 0 or not len(self._rest_pos) or not all(len(p) for p in self._group_pos):
            raise ValueError(f"shares {self.fractions} must be > 0 and sum below 1, and every group and the rest need frames")
        n_epoch = len(self._rest_pos) / (1 - total)
        self.n_group = [round(n_epoch * f) for f in self.fractions]

    def _iter_epoch(self, epoch: int, start: int) -> Iterator[int]:
        g = self._epoch_generator(epoch)
        parts = [self._rest_pos]
        for pos, n in zip(self._group_pos, self.n_group):
            passes = -(-n // len(pos))
            idx = torch.cat([torch.randperm(len(pos), generator=g) for _ in range(passes)])[:n].numpy()
            parts.append(pos[idx])
        positions = np.concatenate(parts)
        order = positions[torch.randperm(len(positions), generator=g).numpy()]
        for k in order[start:]:
            yield self._frame_index(int(k))

    def __len__(self) -> int:
        return len(self._rest_pos) + sum(self.n_group)
