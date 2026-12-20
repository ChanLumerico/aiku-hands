"""Random affine image augmentation that fills the uncovered border by mirroring the image.

lerobot's `RandomAffine` fills the area a shift or rotation uncovers with one colour. A band of constant colour
never appears at evaluation time, and its width tells the model how far the image was moved. `RandomAffineReflect`
draws the same parameters (degrees, translate, scale, shear) and warps with `grid_sample(padding_mode="reflection")`,
so the band shows the mirrored neighbourhood (here: more table) instead. `fill` is accepted but not used.

`register()` makes the type name available to `--dataset.image_transforms.tfs` for the device-side ("gpu") backend;
`scripts/train_aug_image_keys.py` calls it. Nothing in site-packages is modified.
"""

from __future__ import annotations

from typing import Any

import torch
from lerobot.transforms import transforms as lerobot_transforms
from torch import Tensor


class RandomAffineReflect(lerobot_transforms.BatchedRandomAffine):
    def transform(self, frames: Tensor, params: dict[str, Any]) -> Tensor:
        batch_size, num_frames, channels, height, width = frames.shape
        center = torch.zeros(batch_size, 2, device=frames.device)
        if self.center is not None:
            center[:, 0] = self.center[0] - width * 0.5
            center[:, 1] = self.center[1] - height * 0.5
        theta = lerobot_transforms.inverse_affine_matrix_batched(
            params["angle"], params["translate"], params["scale"], params["shear"], center
        )
        grid = lerobot_transforms.affine_grid_batched(theta.to(frames.dtype), height, width)
        flat = frames.reshape(batch_size, num_frames * channels, height, width)
        flat = torch.nn.functional.grid_sample(
            flat, grid, mode=self.interpolation, padding_mode="reflection", align_corners=False
        )
        return flat.reshape(batch_size, num_frames, channels, height, width)


def register() -> None:
    lerobot_transforms._BATCHED_TRANSFORMS["RandomAffineReflect"] = RandomAffineReflect
