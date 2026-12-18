"""CAHMD predictor for images: a ViT over patches of [x_t, z_t, mask] with a DiT backbone."""

import torch
import torch.nn as nn

from src.backbone import DiTBackbone
from src.model import CAHMD


def unpatchify(patches, image_shape, patch_size):
    """(B, n_patches, C * P * P) -> (B, C * H * W)."""
    C, H, W = image_shape
    P = patch_size
    patches = patches.view(-1, H // P, W // P, C, P, P)
    return patches.permute(0, 3, 1, 4, 2, 5).reshape(-1, C * H * W)


def straight_through_clamp(x, low=-1.0, high=1.0):
    """Clamp the values but pass the gradient everywhere.

    A plain clamp has zero gradient outside [low, high], so a training step that pushes all
    loss-carrying outputs past the boundary leaves the model stuck there.
    """
    return x.clamp(low, high).detach() + (x - x.detach())


class ImageOutputClamp(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in {"ste", "hard", "none"}:
            raise ValueError("model.train_clamp must be 'ste', 'hard' or 'none'")
        self.mode = mode

    def forward(self, x):
        if not self.training or self.mode == "hard":
            return x.clamp(-1.0, 1.0)
        if self.mode == "ste":
            return straight_through_clamp(x)
        return x


class ImageTransformer(CAHMD):
    def __init__(
        self,
        schedules,
        image_shape,
        patch_size=4,
        d_model=256,
        n_layers=8,
        n_heads=8,
        dropout=0.0,
        partition="coordinate",
        max_block=1,
        train_clamp="ste",
    ):
        C, H, W = image_shape
        super().__init__(
            schedules, C * H * W, 0, latent_dim=d_model, image_shape=image_shape, partition_cont=partition, max_block=max_block
        )
        self.patch_size = patch_size
        self.output_clamp = ImageOutputClamp(train_clamp)
        self.backbone = DiTBackbone(d_model, n_layers, n_heads, dropout)
        self.vit_patch_embed = nn.Conv2d(2 * C + 1, d_model, kernel_size=patch_size, stride=patch_size)
        self.vit_pos_emb = nn.Parameter(torch.zeros(1, (H // patch_size) * (W // patch_size), d_model))
        nn.init.normal_(self.vit_pos_emb, std=0.02)
        self.vit_head = nn.Linear(d_model, C * patch_size * patch_size)

    def denoise(self, x_cont, z_cont, mask_cont, x_disc, z_disc, mask_disc, t):
        batch = t.shape[0]
        shape = (batch, *self.image_shape)
        pixel_mask = mask_cont.view(shape).any(dim=1, keepdim=True).to(x_cont.dtype)
        inputs = torch.cat([x_cont.view(shape), z_cont.view(shape), pixel_mask], dim=1)
        tokens = self.vit_patch_embed(inputs).flatten(2).transpose(1, 2) + self.vit_pos_emb
        patches = self.output_clamp(self.vit_head(self.backbone(tokens, t, self.schedules.T)))
        pred_cont = unpatchify(patches, self.image_shape, self.patch_size).to(x_cont.dtype)
        return pred_cont, pred_cont.new_zeros((batch, 0, 0))
