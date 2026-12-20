import torch

from aiku_hands.losses.grasp_point import SO101GraspPoint, close_onsets, make_grasp_aux_forward


def test_fk_matches_the_numpy_chain_it_was_extracted_from():
    fk = SO101GraspPoint()
    for c in fk.check:
        tip = fk.tip_from_rad(torch.tensor([c["q_rad"]], dtype=torch.float32))[0]
        assert torch.allclose(tip, torch.tensor(c["tip"], dtype=torch.float32), atol=1e-5)


def test_motor_limits_map_to_usd_limits():
    fk = SO101GraspPoint()
    lo, hi = fk.motor[:, 0].float(), fk.motor[:, 1].float()
    assert torch.allclose(torch.rad2deg(fk.joint_rad(lo)), fk.usd[:, 0].float(), atol=1e-4)
    assert torch.allclose(torch.rad2deg(fk.joint_rad(hi)), fk.usd[:, 1].float(), atol=1e-4)


def test_close_onsets():
    grip = torch.tensor([[10.0, 10, 10, 10],    # command already closed (gripper may still look open): not a new close
                         [50.0, 50, 15, 15],    # valid open -> close: 2
                         [50.0, 50, 50, 15],    # close only in the padded part: none
                         [50.0, 50, 50, 50],    # never closes: none
                         [15.0, 50, 15, 15]])   # closed, opens, closes again: 2
    valid = torch.ones(5, 4, dtype=torch.bool)
    valid[2, 3:] = False
    assert close_onsets(grip, valid, horizon=4).tolist() == [-1, 2, -1, -1, 2]
    assert close_onsets(grip, valid, horizon=2).tolist() == [-1, -1, -1, -1, -1]


def tiny_policy():
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    cfg = ACTConfig(
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (6,)),
                        "observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 32, 32))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (6,))},
        chunk_size=6, n_action_steps=3, dim_model=16, n_heads=2, dim_feedforward=32, n_encoder_layers=1,
        n_vae_encoder_layers=1, latent_dim=4, dropout=0.0, pretrained_backbone_weights=None, device="cpu")
    return ACTPolicy(cfg)


def batch_with_close():
    g = torch.Generator().manual_seed(0)
    action = torch.randn(2, 6, 6, generator=g) * 10
    action[:, :, 5] = torch.tensor([50.0, 50, 10, 10, 10, 10])  # gripper target closes at offset 2
    state = torch.randn(2, 6, generator=g)
    return {"observation.state": state, "observation.images.front": torch.rand(2, 3, 32, 32, generator=g),
            "action": action, "action_is_pad": torch.zeros(2, 6, dtype=torch.bool)}


def make(weight):
    z, o = torch.zeros(6), torch.ones(6)  # identity normalization: units == normalized values
    from lerobot.policies.act.modeling_act import ACTPolicy
    return make_grasp_aux_forward(ACTPolicy.forward, weight, SO101GraspPoint(), z, o, horizon=3)


def test_zero_weight_is_lerobot_loss_and_eval_is_untouched():
    policy = tiny_policy()
    original = type(policy).forward
    b = batch_with_close()
    policy.train()
    torch.manual_seed(1)
    ref, _ = original(policy, b)
    torch.manual_seed(1)
    new, d = make(0.0)(policy, b)
    assert torch.allclose(ref, new) and d["grasp_events"] == 2.0
    policy.eval()
    with torch.no_grad():
        assert torch.equal(original(policy, b)[0], make(0.1)(policy, b)[0])


def test_positive_weight_adds_a_finite_gradient():
    policy = tiny_policy()
    policy.train()
    b = batch_with_close()
    torch.manual_seed(1)
    loss0, _ = make(0.0)(policy, b)
    torch.manual_seed(1)
    loss, d = make(0.1)(policy, b)
    assert d["grasp_aux"] > 0 and abs(loss.item() - loss0.item() - 0.1 * d["grasp_aux"]) < 1e-4
    loss.backward()
    grads = [p.grad for p in policy.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
