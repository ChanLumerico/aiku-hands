"""ACT's L1 action loss with a weight per chunk offset (the first `front` predicted actions count more).

lerobot's ACTPolicy.forward averages |action - prediction| over every valid (non-padded) step and joint. Here each
step t of the chunk gets a weight w_t (1 for t < front, `back_weight` after) and the loss is

    sum_{b,t,j} w_t * valid_{b,t} * |err_{b,t,j}|  /  (sum_{b,t} w_t * valid_{b,t} * n_joints)

so with every weight 1 it is exactly lerobot's loss. Only training uses the weights: in eval mode (the held-out
eval_loss of lerobot-train) the loss is lerobot's own, so that number stays comparable with E003's log.
The model, its config and the checkpoint format are untouched; `sim/act_policy_server.py` loads it unchanged.
"""

from __future__ import annotations

import torch
from torch import Tensor


def chunk_weights(chunk_size: int, front: int, back_weight: float) -> Tensor:
    """Weight per chunk offset: 1 for the first `front` steps, `back_weight` for the rest."""
    w = torch.full((chunk_size,), float(back_weight))
    w[:front] = 1.0
    return w


def weighted_l1(target: Tensor, pred: Tensor, action_is_pad: Tensor, weights: Tensor) -> Tensor:
    """target, pred (B, T, J); action_is_pad (B, T) bool; weights (T,)."""
    w = weights.to(pred.device, pred.dtype)[None, :] * (~action_is_pad).to(pred.dtype)  # (B, T)
    abs_err = (target - pred).abs()
    return (abs_err * w[..., None]).sum() / (w.sum() * abs_err.shape[-1]).clamp_min(1e-12)


def make_weighted_forward(original_forward, front: int, back_weight: float):
    """Wrap ACTPolicy.forward: same model call and KL term, weighted L1 while training."""
    from lerobot.utils.constants import ACTION, OBS_IMAGES

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        if not self.training:
            return original_forward(self, batch)
        if self.config.image_features:
            batch = dict(batch)
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]
        actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)
        weights = chunk_weights(actions_hat.shape[1], front, back_weight)
        l1_w = weighted_l1(batch[ACTION], actions_hat, batch["action_is_pad"], weights)
        with torch.no_grad():
            l1_plain = weighted_l1(batch[ACTION], actions_hat, batch["action_is_pad"], torch.ones_like(weights))
        loss_dict = {"l1_loss": l1_plain.item(), "l1_loss_weighted": l1_w.item()}
        loss = l1_w
        if self.config.use_vae and log_sigma_x2_hat is not None:
            mean_kld = (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - log_sigma_x2_hat.exp())).sum(-1).mean()
            loss_dict["kld_loss"] = mean_kld.item()
            loss = l1_w + mean_kld * self.config.kl_weight
        return loss, loss_dict

    return forward
