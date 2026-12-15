"""Goal-conditioned ACT (src/aiku_hands/policies/goal_act): the properties the experiment relies on."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from lerobot.configs.types import FeatureType, PolicyFeature

from aiku_hands.policies.goal_act.configuration_goal_act import GoalACTConfig
from aiku_hands.policies.goal_act.modeling_goal_act import GRASP, NONE, RELEASE, GoalACTPolicy

N_FRAMES, CHUNK = 12, 10


def make(tmp_path: Path, targets: bool = True, **over) -> GoalACTPolicy:
    table = tmp_path / "targets.npz"
    if targets:
        stage = np.array([GRASP, RELEASE, NONE] * 4, dtype=np.int8)
        xy = np.where(stage[:, None] == NONE, np.nan, np.random.default_rng(0).uniform([2.05, -0.5], [2.5, -0.2], (N_FRAMES, 2))).astype(np.float32)
        np.savez(table, stage=stage, xy=xy, grid_origin=np.float32([2.0325878, -0.55000526]), grid_shape=np.int32([25, 18]), cell_m=np.float32(0.02))
    cfg = GoalACTConfig(
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (6,)),
                        "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 96, 128)),
                        "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, 96, 128))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
        chunk_size=CHUNK, n_action_steps=5, dim_model=64, n_heads=4, dim_feedforward=128, n_encoder_layers=1,
        n_vae_encoder_layers=1, pretrained_backbone_weights=None, device="cpu",
        goal_targets=str(table) if targets else None, **over)
    return GoalACTPolicy(cfg)


def batch(seed: int, b: int = 3) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"observation.state": torch.randn(b, 6, generator=g), "observation.images.front": torch.rand(b, 3, 96, 128, generator=g),
            "observation.images.wrist": torch.rand(b, 3, 96, 128, generator=g), "action": torch.randn(b, CHUNK, 6, generator=g),
            "action_is_pad": torch.zeros(b, CHUNK, dtype=torch.bool), "index": torch.tensor([0, 1, 2])}


def test_goal_does_not_depend_on_the_future_actions(tmp_path):
    policy = make(tmp_path).train()  # training mode: the VAE encoder reads the actions and feeds the latent token
    a, b = batch(0), batch(0)
    b["action"] = b["action"] + 5.0
    out = []
    for x in (a, b):
        torch.manual_seed(1)  # same dropout masks and latent noise
        policy(x)
        out.append({k: v.clone() for k, v in policy.model.goal.items()})
    for k in ("stage_logits", "cell_logits", "offset"):
        assert torch.equal(out[0][k], out[1][k]), k


def test_decoder_memory_and_positions_grow_by_one_token(tmp_path):
    policy = make(tmp_path).eval()
    seen = {}
    policy.model.decoder.register_forward_hook(lambda m, args, kwargs, out: seen.update(mem=args[1], pos=kwargs["encoder_pos_embed"]), with_kwargs=True)
    policy.predict_action_chunk(batch(0))
    n_in = policy.model._encoder_input[0].shape[0]
    assert seen["mem"].shape[0] == seen["pos"].shape[0] == n_in + 1


def test_goal_zero_only_zeroes_the_token(tmp_path):
    policy = make(tmp_path, goal_zero=True).eval()
    seen = {}
    policy.model.decoder.register_forward_hook(lambda m, args, kwargs, out: seen.update(mem=args[1]), with_kwargs=True)
    policy.predict_action_chunk(batch(0))
    assert torch.count_nonzero(seen["mem"][-1]) == 0 and torch.count_nonzero(seen["mem"][:-1]) > 0
    assert policy.model.goal["stage_logits"].shape == (3, 3)  # the head still answers


def test_loss_has_the_goal_terms_and_trains_the_head(tmp_path):
    policy = make(tmp_path).train()
    loss, d = policy(batch(0))
    assert torch.isfinite(loss) and {"goal_stage_loss", "goal_pos_loss", "goal_hit3", "l1_loss"} <= set(d)
    loss.backward()
    assert policy.model.goal_cell_head.weight.grad.abs().sum() > 0 and policy.model.goal_token_mlp[0].weight.grad.abs().sum() > 0
    plain = make(tmp_path, targets=False).train()
    assert "goal_stage_loss" not in plain(batch(0))[1]  # no table (as at inference time): ACT's own loss


def test_grid_round_trip(tmp_path):
    model = make(tmp_path).model
    assert model.config.goal_grid_origin == pytest.approx((2.0325878, -0.55000526))  # the table's grid, not the default
    xy = torch.tensor([[2.05, -0.5], [2.41, -0.213], [2.2999, -0.3001]])
    cell, offset = model.cell_of(xy)
    assert offset.abs().max() <= 0.5 and torch.allclose(model.place_of(cell, offset), xy, atol=1e-6)


def test_save_and_load_give_the_same_chunk(tmp_path):
    policy = make(tmp_path).eval()
    policy.save_pretrained(tmp_path / "ckpt")
    again = GoalACTPolicy.from_pretrained(tmp_path / "ckpt").eval()
    x = batch(0)
    assert torch.equal(policy.predict_action_chunk(dict(x)), again.predict_action_chunk(dict(x)))


def test_targets_follow_the_next_event_and_never_cross_one():
    from build_goal_targets import label_episode

    grip = np.r_[np.full(30, 50.0), np.full(20, 5.0), np.full(30, 50.0), np.full(10, 5.0)]  # close at 30, open at 50, close at 80
    n = len(grip)
    state, action = np.zeros((n, 6)), np.zeros((n, 6))
    action[:, 5] = grip
    tip = np.tile([2.2, -0.4, 0.94], (n, 1))
    tip[30:50, 2] += np.linspace(0, 0.08, 20)  # lifted after the first close; the second close (row 80) lifts nothing
    stage, xy, rows = label_episode(state, action, tip, ahead=100)
    assert (stage[:31] == GRASP).all() and rows[0] == 30 and rows[30] == 0
    assert (stage[31:51] == RELEASE).all() and rows[31] == 19
    assert (stage[51:] == NONE).all() and np.isnan(xy[51:]).all()


@pytest.mark.parametrize("name", ["goal_act"])
def test_lerobot_finds_the_policy_by_name(name):
    from lerobot.policies.factory import get_policy_class

    assert get_policy_class(name) is GoalACTPolicy
