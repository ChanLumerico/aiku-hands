"""Pre- and post-processing of the goal-conditioned ACT: exactly ACT's (the goal targets are looked up by frame index
inside the policy, not carried through the pipeline)."""

from __future__ import annotations

from lerobot.policies.act.processor_act import make_act_pre_post_processors


def make_goal_act_pre_post_processors(config, dataset_stats=None):
    return make_act_pre_post_processors(config, dataset_stats)
