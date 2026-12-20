import torch

from aiku_hands.losses.chunk_weighted_l1 import chunk_weights, make_weighted_forward, weighted_l1


def lerobot_l1(target, pred, is_pad):  # the formula in lerobot ACTPolicy.forward
    abs_err = torch.nn.functional.l1_loss(target, pred, reduction="none")
    valid = ~is_pad.unsqueeze(-1)
    return (abs_err * valid).sum() / (valid.sum() * abs_err.shape[-1]).clamp_min(1)


def test_unit_weights_equal_lerobot_loss_with_padding():
    g = torch.Generator().manual_seed(0)
    t, p = torch.randn(4, 10, 6, generator=g), torch.randn(4, 10, 6, generator=g)
    pad = torch.zeros(4, 10, dtype=torch.bool)
    pad[1, 7:] = True
    pad[3, 2:] = True
    assert torch.allclose(weighted_l1(t, p, pad, torch.ones(10)), lerobot_l1(t, p, pad))


def test_front_weighting_by_hand():
    w = chunk_weights(4, front=2, back_weight=0.5)
    assert w.tolist() == [1.0, 1.0, 0.5, 0.5]
    t = torch.zeros(1, 4, 2)
    p = torch.tensor([[[1.0, 1.0], [2.0, 2.0], [4.0, 4.0], [8.0, 8.0]]])
    pad = torch.tensor([[False, False, False, True]])  # last step padded: excluded from sum and denominator
    expected = (1 * 2 + 1 * 4 + 0.5 * 8) / ((1 + 1 + 0.5) * 2)
    assert torch.isclose(weighted_l1(t, p, pad, w), torch.tensor(expected))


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


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    pad = torch.zeros(2, 6, dtype=torch.bool)
    pad[1, 4:] = True
    return {"observation.state": torch.randn(2, 6, generator=g),
            "observation.images.front": torch.rand(2, 3, 32, 32, generator=g),
            "action": torch.randn(2, 6, 6, generator=g), "action_is_pad": pad}


def run(forward, policy, b, seed=1):
    torch.manual_seed(seed)  # the VAE latent is sampled while training
    return forward(policy, b)


def test_policy_forward_unit_weights_match_lerobot_and_eval_is_untouched():
    policy = tiny_policy()
    original = type(policy).forward
    b = batch()
    policy.train()
    loss_ref, d_ref = run(original, policy, b)
    loss_new, d_new = run(make_weighted_forward(original, front=6, back_weight=0.5), policy, b)
    assert torch.allclose(loss_ref, loss_new) and abs(d_ref["kld_loss"] - d_new["kld_loss"]) < 1e-7
    assert abs(d_new["l1_loss"] - d_new["l1_loss_weighted"]) < 1e-7
    loss_ref.backward()
    g_ref = [p.grad.clone() for p in policy.parameters() if p.grad is not None]
    policy.zero_grad(set_to_none=True)
    loss_new.backward()
    g_new = [p.grad for p in policy.parameters() if p.grad is not None]
    assert all(torch.allclose(a, c, atol=1e-7) for a, c in zip(g_ref, g_new))
    policy.eval()
    with torch.no_grad():
        assert torch.equal(original(policy, b)[0], make_weighted_forward(original, 3, 0.5)(policy, b)[0])


def test_policy_forward_front_weighting_changes_only_the_l1_term():
    policy = tiny_policy()
    original = type(policy).forward
    policy.train()
    b = batch()
    loss, d = run(make_weighted_forward(original, front=3, back_weight=0.5), policy, b)
    assert abs(d["l1_loss"] - run(original, policy, b)[1]["l1_loss"]) < 1e-6
    assert abs(loss.item() - (d["l1_loss_weighted"] + d["kld_loss"] * policy.config.kl_weight)) < 1e-5
    assert abs(d["l1_loss_weighted"] - d["l1_loss"]) > 1e-6
