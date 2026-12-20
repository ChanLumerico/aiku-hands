"""Goal-conditioned ACT: lerobot 0.7.0 ACT that first says which place it will grasp or release at next, and whose
action decoder reads that answer.

Why: ACT has no variable for "which orange". When the arm hovers over the table the planned close point is mostly not
on any orange, and the joints alone cannot tell which orange is next (local L060; joint plan 2026-12-14, 6.1 B).

What changes, and nothing else:
  goal head     reads the tokens that go INTO ACT's encoder, without the latent token: the joint token and the image
                tokens with their position embeddings. It never reads the encoder output, which in training has mixed
                in the VAE latent made from the future actions. A few learned queries (shifted by the joint token)
                attention-pool those tokens; an MLP gives the stage of the next gripper event (grasp / release / none),
                its cell on a horizontal grid, and an offset inside the cell (a cell, not a mean of candidate places).
  goal token    stage and place (arg max, detached) are embedded into one token that is appended to the memory the
                decoder attends to, with its own position embedding. `goal_zero` zeroes its content (control arm).
  loss          ACT's loss + goal_stage_weight * CE(stage) + goal_pos_weight * (CE(cell) + L1(offset) in units of
                goal_dist_scale_m), with targets from scripts/build_goal_targets.py looked up by the frame `index`.

The ACT forward pass is not copied: two forward pre-hooks keep the encoder's input and extend the decoder's memory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.act.modeling_act import ACT, ACTPolicy, ACTTemporalEnsembler

from .configuration_goal_act import GoalACTConfig

GRASP, RELEASE, NONE = 0, 1, 2
N_FREQ = 8


class GoalACT(ACT):
    def __init__(self, config: GoalACTConfig) -> None:
        super().__init__(config)
        if not (config.robot_state_feature and config.image_features) or config.env_state_feature:
            raise ValueError("goal_act expects joint state and images (token layout: latent, joints, image tokens)")
        d, (gx, gy) = config.dim_model, config.goal_grid_shape
        self.goal_queries = nn.Embedding(config.goal_queries, d)
        self.goal_attn = nn.MultiheadAttention(d, config.n_heads, dropout=config.dropout)
        self.goal_mlp = nn.Sequential(nn.Linear((config.goal_queries + 1) * d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.goal_stage_head = nn.Linear(d, 3)
        self.goal_cell_head = nn.Linear(d, gx * gy)
        self.goal_offset_head = nn.Linear(d, 2)
        self.goal_token_mlp = nn.Sequential(nn.Linear(3 + 4 * N_FREQ, d), nn.ReLU(), nn.Linear(d, d))
        self.goal_pos_embed = nn.Embedding(1, d)
        self.register_buffer("goal_origin", torch.tensor(config.goal_grid_origin, dtype=torch.float32), persistent=False)
        self.register_buffer("goal_freq", 2.0 ** torch.arange(N_FREQ, dtype=torch.float32) * torch.pi, persistent=False)
        self.goal: dict[str, Tensor] = {}
        self._encoder_input: tuple[Tensor, Tensor] | None = None
        self.encoder.register_forward_pre_hook(self._keep_encoder_input, with_kwargs=True)
        self.decoder.register_forward_pre_hook(self._add_goal_token, with_kwargs=True)

    # ---- grid ----------------------------------------------------------------------------------------------------
    def cell_of(self, xy: Tensor) -> tuple[Tensor, Tensor]:
        """world xy (N, 2) -> (cell index (N,), offset from the cell centre in cells (N, 2))"""
        gx, gy = self.config.goal_grid_shape
        rel = (xy - self.goal_origin) / self.config.goal_cell_m
        ij = torch.stack([rel[:, 0].floor().clamp(0, gx - 1), rel[:, 1].floor().clamp(0, gy - 1)], dim=-1)
        return (ij[:, 0] * gy + ij[:, 1]).long(), rel - (ij + 0.5)

    def place_of(self, cell: Tensor, offset: Tensor) -> Tensor:
        """(cell index (N,), offset in cells (N, 2)) -> world xy (N, 2)"""
        gy = self.config.goal_grid_shape[1]
        ij = torch.stack([torch.div(cell, gy, rounding_mode="floor"), cell % gy], dim=-1).to(offset.dtype)
        return self.goal_origin + (ij + 0.5 + offset) * self.config.goal_cell_m

    # ---- the two hooks -------------------------------------------------------------------------------------------
    def _keep_encoder_input(self, module, args, kwargs) -> None:
        self._encoder_input = (args[0], kwargs["pos_embed"])  # (S, B, D) tokens and (S, 1, D) positions: latent, joints, images

    def _add_goal_token(self, module, args, kwargs):
        tokens, pos = self._encoder_input
        tokens, pos = tokens[1:], pos[1:]  # without the latent token: nothing of the future actions reaches the goal
        b = tokens.shape[1]
        memory = tokens + pos
        query = self.goal_queries.weight.unsqueeze(1) + tokens[:1]  # (Q, B, D), shifted by the joint token
        pooled, _ = self.goal_attn(query, memory, memory, need_weights=False)
        h = self.goal_mlp(torch.cat([pooled.transpose(0, 1).reshape(b, -1), tokens[0]], dim=-1))
        stage_logits, cell_logits, offset = self.goal_stage_head(h), self.goal_cell_head(h), self.goal_offset_head(h)
        stage, cell = stage_logits.argmax(-1), cell_logits.argmax(-1)
        xy = self.place_of(cell, offset.clamp(-0.5, 0.5))
        self.goal = dict(stage_logits=stage_logits, cell_logits=cell_logits, offset=offset, stage=stage, xy=xy)
        gx, gy = self.config.goal_grid_shape
        u = (xy - self.goal_origin) / (self.config.goal_cell_m * torch.tensor([gx, gy], device=xy.device, dtype=xy.dtype))
        ang = u.unsqueeze(-1) * self.goal_freq  # (B, 2, F)
        place = torch.cat([ang.sin(), ang.cos()], dim=-1).reshape(b, -1) * (stage != NONE).unsqueeze(-1)
        token = self.goal_token_mlp(torch.cat([F.one_hot(stage, 3).to(place.dtype), place], dim=-1).detach())
        if self.config.goal_zero:
            token = torch.zeros_like(token)
        decoder_in, encoder_out = args
        kwargs = dict(kwargs)
        kwargs["encoder_pos_embed"] = torch.cat([kwargs["encoder_pos_embed"], self.goal_pos_embed.weight.unsqueeze(1)], dim=0)
        return (decoder_in, torch.cat([encoder_out, token.unsqueeze(0).to(encoder_out.dtype)], dim=0)), kwargs


class GoalACTPolicy(ACTPolicy):
    config_class = GoalACTConfig
    name = "goal_act"

    def __init__(self, config: GoalACTConfig, **kwargs):
        super(ACTPolicy, self).__init__(config)  # PreTrainedPolicy: the model is built once, as GoalACT
        config.validate_features()
        self.config = config
        self.has_targets = bool(config.goal_targets) and Path(config.goal_targets).is_file()
        if self.has_targets:  # training: the table of scripts/build_goal_targets.py; its grid becomes the policy's (saved in the config)
            z = np.load(config.goal_targets)
            config.goal_grid_origin = tuple(float(v) for v in z["grid_origin"])
            config.goal_grid_shape = tuple(int(v) for v in z["grid_shape"])
            config.goal_cell_m = float(z["cell_m"])
        self.model = GoalACT(config)
        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)
        self.reset()
        if self.has_targets:  # looked up by the frame index of a batch; not saved with the checkpoint
            self.register_buffer("goal_stage", torch.from_numpy(z["stage"].astype(np.int64)), persistent=False)
            self.register_buffer("goal_xy", torch.from_numpy(np.nan_to_num(z["xy"]).astype(np.float32)), persistent=False)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        loss, loss_dict = super().forward(batch)  # ACT's L1 + KL; the hooks have left the head's answers in self.model.goal
        if not self.has_targets:
            return loss, loss_dict
        cfg, g = self.config, self.model.goal
        index = batch["index"].long().reshape(-1)
        stage, xy = self.goal_stage[index], self.goal_xy[index]
        stage_loss = F.cross_entropy(g["stage_logits"], stage)
        loss_dict.update(goal_stage_loss=stage_loss.item(), goal_stage_acc=(g["stage"] == stage).float().mean().item())
        loss = loss + cfg.goal_stage_weight * stage_loss
        has = stage != NONE
        if has.any():
            cell, offset = self.model.cell_of(xy[has])
            pos_loss = F.cross_entropy(g["cell_logits"][has], cell) + \
                F.l1_loss(g["offset"][has], offset) * cfg.goal_cell_m / cfg.goal_dist_scale_m
            dist = torch.linalg.norm(g["xy"][has] - xy[has], dim=-1)
            loss_dict.update(goal_pos_loss=pos_loss.item(), goal_hit3=(dist <= 0.03).float().mean().item())
            loss = loss + cfg.goal_pos_weight * pos_loss
        return loss, loss_dict
