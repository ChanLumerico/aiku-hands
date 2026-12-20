"""Grasp-point auxiliary loss for ACT: supervise where the predicted joint targets put the grasp point at a close.

At the first gripper close inside the executed part of the chunk (the gripper target drops to <= close_thr after an
earlier valid target of the same chunk was open, >= open_thr), the loss is the horizontal distance between
the grasp point under the predicted joint targets and under the demonstration's targets (SO-101 forward kinematics in
the LeIsaac scene, constants in so101_fk.json), divided by `scale_m`:

    loss = lerobot ACT loss (L1 + kl_weight * KL) + weight * mean_over_close_events(|xy_pred - xy_demo|) / scale_m

Batches without a close event add 0. Only training uses it: in eval mode (the held-out eval_loss of lerobot-train) the
loss is lerobot's own. The model, its config and the checkpoint format are untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor

from aiku_hands.losses.chunk_weighted_l1 import weighted_l1

FK_JSON = Path(__file__).with_name("so101_fk.json")


class SO101GraspPoint:
    """Joint targets in lerobot units -> grasp point in the world frame (metres), batched and differentiable."""

    def __init__(self, path: Path = FK_JSON):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.X0 = torch.tensor([c["X0"] for c in d["chain"]], dtype=torch.float64)
        self.X1_inv = torch.tensor([c["X1_inv"] for c in d["chain"]], dtype=torch.float64)
        self.axes = [c["axis"] for c in d["chain"]]
        self.signs = [float(c["sign"]) for c in d["chain"]]
        self.c_local = torch.tensor(d["c_local"], dtype=torch.float64)
        self.root = torch.tensor(d["root"], dtype=torch.float64)
        self.usd = torch.tensor(d["usd_limits_deg"], dtype=torch.float64)[:5]
        self.motor = torch.tensor(d["motor_limits"], dtype=torch.float64)[:5]
        self.check = d.get("check", [])

    def _on(self, ref: Tensor) -> dict[str, Tensor]:
        return {k: getattr(self, k).to(ref.device, ref.dtype) for k in ("X0", "X1_inv", "c_local", "root", "usd", "motor")}

    def joint_rad(self, units: Tensor) -> Tensor:
        """(..., 5) lerobot units of the five arm joints -> radians (LeIsaac motor-limit -> USD-limit mapping)."""
        c = self._on(units)
        m, u = c["motor"], c["usd"]
        deg = (units - m[:, 0]) / (m[:, 1] - m[:, 0]) * (u[:, 1] - u[:, 0]) + u[:, 0]
        return torch.deg2rad(deg)

    def tip_from_rad(self, q: Tensor) -> Tensor:
        """(N, 5) joint angles in radians -> (N, 3) grasp point."""
        c = self._on(q)
        n = q.shape[0]
        T = c["root"].expand(n, 4, 4)
        for j, (axis, sign) in enumerate(zip(self.axes, self.signs)):
            a = sign * q[:, j]
            cs, sn = torch.cos(a), torch.sin(a)
            R = torch.eye(4, dtype=q.dtype, device=q.device).repeat(n, 1, 1)
            i0, i1 = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[axis]
            R[:, i0, i0], R[:, i0, i1], R[:, i1, i0], R[:, i1, i1] = cs, -sn, sn, cs
            T = T @ c["X0"][j] @ R @ c["X1_inv"][j]
        return T[:, :3, 3] + T[:, :3, :3] @ c["c_local"]

    def tip(self, units: Tensor) -> Tensor:
        return self.tip_from_rad(self.joint_rad(units))


def close_onsets(grip: Tensor, valid: Tensor, horizon: int = 25, open_thr: float = 38.0,
                 close_thr: float = 20.0) -> Tensor:
    """grip (B, T) gripper targets, valid (B, T) -> (B,) first close index in [0, horizon) or -1.

    Only the chunk's own valid targets arm the detector. The observed gripper state is not used: while the gripper
    holds an orange its measured opening stays wide although the command is already closed (Codex, exchange 1).
    """
    armed = torch.zeros(grip.shape[0], dtype=torch.bool, device=grip.device)
    onset = torch.full((grip.shape[0],), -1, dtype=torch.long, device=grip.device)
    for k in range(min(horizon, grip.shape[1])):
        g, v = grip[:, k], valid[:, k]
        hit = armed & v & (g <= close_thr) & (onset < 0)
        onset[hit] = k
        armed = armed | (v & (g >= open_thr))
    return onset


def make_grasp_aux_forward(original_forward, weight: float, fk: SO101GraspPoint, action_mean: Tensor,
                           action_std: Tensor, scale_m: float = 0.05, horizon: int = 25):
    """Wrap ACTPolicy.forward: lerobot's L1 + KL, plus the grasp-point term while training."""
    from lerobot.utils.constants import ACTION, OBS_IMAGES

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        if not self.training:
            return original_forward(self, batch)
        if self.config.image_features:
            batch = dict(batch)
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]
        actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)
        target, pad = batch[ACTION], batch["action_is_pad"]
        l1 = weighted_l1(target, actions_hat, pad, torch.ones(actions_hat.shape[1]))
        loss_dict = {"l1_loss": l1.item()}
        loss = l1
        if self.config.use_vae and log_sigma_x2_hat is not None:
            mean_kld = (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - log_sigma_x2_hat.exp())).sum(-1).mean()
            loss_dict["kld_loss"] = mean_kld.item()
            loss = loss + mean_kld * self.config.kl_weight
        am, asd = action_mean.to(target.device), action_std.to(target.device)
        gt = target * asd + am
        onset = close_onsets(gt[..., -1].detach(), ~pad, horizon)
        rows = torch.nonzero(onset >= 0).flatten()
        if len(rows):
            k = onset[rows]
            pred_u = (actions_hat * asd + am)[rows, k, :5]
            with torch.no_grad():
                tip_gt = fk.tip(gt[rows, k, :5])
            tip_pred = fk.tip(pred_u)  # float32: MPS has no float64
            aux = torch.linalg.norm((tip_pred - tip_gt)[:, :2], dim=-1).mean().to(loss.dtype) / scale_m
            loss = loss + weight * aux
            loss_dict["grasp_aux"] = aux.item()
        else:
            loss_dict["grasp_aux"] = 0.0
        loss_dict["grasp_events"] = float(len(rows))
        return loss, loss_dict

    return forward
