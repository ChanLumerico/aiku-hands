"""Training sampler that never starts a sample inside listed frame ranges.

lerobot 0.7.0 trains map-style datasets with `EpisodeAwareSampler`: each epoch is one permutation of all training
frames. The frame drawn is the observation and its action chunk is that frame's row and the rows after it.
`ExcludeFramesSampler` removes the given (episode, first frame, end frame) ranges from that permutation, so no
observation comes from them. The rows stay in the dataset: a sample that starts less than a chunk before a range
still has the first rows of the range among its action targets, and the normalization statistics and the held-out
split are those of plain lerobot-train.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import torch
from lerobot.datasets.sampler import EpisodeAwareSampler


def parse_ranges(spec: str) -> list[tuple[int, int, int]]:
    """`"11:16-231,33:789-996"` -> [(11, 16, 231), (33, 789, 996)]: episode index, first frame, end frame (exclusive)."""
    ranges = []
    for part in spec.split(","):
        episode, frames = part.split(":")
        first, end = frames.split("-")
        ranges.append((int(episode), int(first), int(end)))
    return ranges


class ExcludeFramesSampler(EpisodeAwareSampler):
    def __init__(self, dataset_from_indices, dataset_to_indices, *, exclude: Sequence[tuple[int, int, int]], **kwargs):
        """`exclude`: (episode index, first frame, end frame) with frames counted from the start of the episode, end
        exclusive. The other arguments are those of `EpisodeAwareSampler`. Epochs are always shuffled.
        """
        super().__init__(dataset_from_indices, dataset_to_indices, **{**kwargs, "shuffle": True})
        lengths = np.diff(self._cum_lengths, prepend=0)
        absolute = np.concatenate([np.arange(s, s + n) for s, n in zip(self._starts, lengths)])  # position -> frame
        from_i, to_i = np.asarray(dataset_from_indices), np.asarray(dataset_to_indices)
        dropped = np.zeros(int(to_i.max()), dtype=bool)
        for episode, first, end in exclude:
            if not 0 <= first < end <= to_i[episode] - from_i[episode]:
                raise ValueError(f"range {first}-{end} is outside episode {episode} ({to_i[episode] - from_i[episode]} frames)")
            dropped[from_i[episode] + first:from_i[episode] + end] = True
        self._kept_pos = np.flatnonzero(~dropped[absolute])
        self.n_excluded = self._num_frames - len(self._kept_pos)
        if not len(self._kept_pos):
            raise ValueError("every training frame is excluded")

    def _iter_epoch(self, epoch: int, start: int) -> Iterator[int]:
        order = self._kept_pos[torch.randperm(len(self._kept_pos), generator=self._epoch_generator(epoch)).numpy()]
        for k in order[start:]:
            yield self._frame_index(int(k))

    def __len__(self) -> int:
        return len(self._kept_pos)
