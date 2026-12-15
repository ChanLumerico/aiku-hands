"""Configuration of the goal-conditioned ACT. Every ACT field keeps its meaning and default."""

from __future__ import annotations

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig


@PreTrainedConfig.register_subclass("goal_act")
@dataclass
class GoalACTConfig(ACTConfig):
    """ACT plus a goal head (modeling_goal_act.py).

    The head classifies the stage of the next gripper event (grasp / release / none) and its horizontal place on a grid
    of `goal_cell_m` cells (world frame of the LeIsaac scene), plus an offset inside the cell. `goal_targets` is the
    table of scripts/build_goal_targets.py; it is read in training only, and its grid then replaces the three grid
    fields (the defaults are that script's grid for the cohab orange dataset, rounded). `goal_zero` is the control arm:
    the head and its loss stay, the decoder gets a zeroed token.
    """

    goal_grid_origin: tuple[float, float] = (2.033, -0.55)
    goal_grid_shape: tuple[int, int] = (25, 18)
    goal_cell_m: float = 0.02
    goal_queries: int = 4
    goal_stage_weight: float = 0.1
    goal_pos_weight: float = 0.1
    goal_dist_scale_m: float = 0.05
    goal_targets: str | None = None
    goal_zero: bool = False
