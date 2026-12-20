"""Goal-conditioned ACT ("goal_act"): ACT that first predicts where the next grasp or release will be and hands that
prediction to its action decoder. Importing this package registers the policy type with lerobot."""

from .configuration_goal_act import GoalACTConfig

__all__ = ["GoalACTConfig"]
