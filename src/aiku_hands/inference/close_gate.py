"""Postpone a late gripper close so that the policy looks again right before it closes.

The sim executes the first `horizon` actions of every returned chunk open-loop. When the chunk closes the gripper
late in that span, the close was planned from an image taken up to `horizon` steps earlier. `CloseGate` holds the
arm `lead` steps before the planned close (gripper still open) for the rest of the chunk; the next regular query
then sees the scene from right in front of the object and plans the close itself. The model, the query period and
the number of executed actions do not change.

Rule, on the gripper command (last action dimension, lerobot units 0..100) of the executed span:
  close onset c  the first index whose command is <= close_thr after a command >= open_thr. The "has been open"
                 memory carries over between chunks (updated with what was actually returned); reset() clears it.
  gate           if c >= max(min_index, lead), the command at c - lead is still >= open_thr, and the previous chunk
                 was not gated: every action after index c - lead becomes a copy of the action at c - lead.
The chunk after a gated one is returned unchanged: the gate never fires on two chunks in a row. Whether the model
closes in that next chunk is its own decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CloseGate:
    horizon: int = 25
    min_index: int = 5
    lead: int = 5
    open_thr: float = 38.0
    close_thr: float = 20.0
    last_onset: int = field(default=-1, init=False)  # close onset in the last chunk, -1 = none
    last_gated: bool = field(default=False, init=False)
    _armed: bool = field(default=False, init=False)

    def reset(self) -> None:
        self.last_onset, self.last_gated, self._armed = -1, False, False

    def _scan(self, grip: np.ndarray, armed: bool) -> tuple[int, bool]:
        """(index of the first close onset in the span or -1, the memory after the whole span)"""
        onset = -1
        for i, g in enumerate(grip):
            if g >= self.open_thr:
                armed = True
            elif armed and g <= self.close_thr:
                armed = False
                if onset < 0:
                    onset = i
        return onset, armed

    def __call__(self, chunk: np.ndarray) -> np.ndarray:
        """chunk: (chunk_size, action_dim). Returns the chunk to execute (a copy if it was changed)."""
        onset, _ = self._scan(chunk[: self.horizon, -1], self._armed)
        hold = onset - self.lead
        gated = onset >= max(self.min_index, self.lead) and chunk[hold, -1] >= self.open_thr and not self.last_gated
        if gated:
            chunk = chunk.copy()
            chunk[hold + 1 :] = chunk[hold]
        _, self._armed = self._scan(chunk[: self.horizon, -1], self._armed)
        self.last_onset, self.last_gated = onset, bool(gated)
        return chunk
