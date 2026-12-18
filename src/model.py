"""CAHMD forward process and the interface of its clean-data predictor."""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from src.masking import sample_mask


@dataclass
class Prediction:
    """Predictor outputs on a noised batch, with the entries that enter the loss."""

    t: torch.Tensor
    pred_cont: torch.Tensor  # (B, n_cont) point predictions
    logits_disc: torch.Tensor  # (B, n_disc, V) categorical logits
    target_cont: torch.Tensor
    target_disc: torch.Tensor
    loss_mask_cont: torch.Tensor  # masked by the diffusion and observed in the data
    loss_mask_disc: torch.Tensor


class CAHMD(nn.Module):
    """Continuously-Augmented Hybrid Masked Diffusion.

    A data point has `n_cont` continuous and `n_disc` discrete coordinates. Each
    coordinate carries a masked value x_t and a continuous latent z_t: scalar for
    continuous coordinates (identity embedding), `latent_dim`-dimensional for
    discrete ones (token embedding).

    Subclasses implement the predictor `denoise` and, when `n_disc > 0`, provide
    `embed_tokens`, the buffer `mask_tokens` (n_disc,) and the buffer
    `allowed_tokens` (n_disc or 1, V) of tokens that may be sampled.
    """

    def __init__(
        self,
        schedules,
        n_cont,
        n_disc,
        latent_dim,
        image_shape=None,
        partition_cont="coordinate",
        partition_disc="coordinate",
        max_block=1,
    ):
        super().__init__()
        self.schedules = schedules
        self.n_cont = int(n_cont)
        self.n_disc = int(n_disc)
        self.latent_dim = int(latent_dim)
        self.image_shape = image_shape
        self.partition_cont = partition_cont
        self.partition_disc = partition_disc
        self.max_block = int(max_block)
        self.register_buffer("mask_tokens", torch.zeros(self.n_disc, dtype=torch.long), persistent=False)

    def denoise(self, x_cont, z_cont, mask_cont, x_disc, z_disc, mask_disc, t):
        """Predict clean data from the augmented state: returns (pred_cont, logits_disc)."""
        raise NotImplementedError

    def embed_tokens(self, tokens):
        """Clean latents e(x) of discrete coordinates: (B, n_disc) -> (B, n_disc, latent_dim)."""
        return torch.zeros((*tokens.shape, self.latent_dim), device=tokens.device)

    def corruptible(self, x_disc) -> Optional[torch.Tensor]:
        """Discrete positions the forward process may mask (None = all)."""
        return None

    def forward(self, x_cont, x_disc, miss_cont=None, miss_disc=None, group_ids=None):
        """Noise a clean batch at a random step and predict it back.

        `miss_*` (True = missing in the data) enables observed-mask gating: missing
        coordinates are always masked, carry pure-noise latents and are excluded
        from the loss. Pass None when the batch is complete.
        """
        batch = x_cont.shape[0]
        t = self.schedules.sample_steps(batch)
        keep = self.schedules.alpha_bar[t]

        mask_cont = sample_mask(self.partition_cont, keep, self.n_cont, self.image_shape, self.max_block)
        mask_disc = sample_mask(self.partition_disc, keep, self.n_disc, group_ids=group_ids)
        valid = self.corruptible(x_disc)
        if valid is not None:
            mask_disc = mask_disc & valid
        loss_mask_cont, loss_mask_disc = mask_cont, mask_disc
        if miss_cont is not None:
            mask_cont = mask_cont | miss_cont
            loss_mask_cont = mask_cont & ~miss_cont
        if miss_disc is not None:
            mask_disc = mask_disc | (miss_disc if valid is None else miss_disc & valid)
            loss_mask_disc = mask_disc & ~miss_disc

        x_cont_t = torch.where(mask_cont, 0.0, x_cont)
        x_disc_t = torch.where(mask_disc, self.mask_tokens, x_disc)
        gamma = self.schedules.gamma_bar[t]
        z_cont_t = self._noise_latent(x_cont, gamma.view(batch, 1), mask_cont, miss_cont)
        z_disc_t = self._noise_latent(
            self.embed_tokens(x_disc),
            gamma.view(batch, 1, 1),
            mask_disc.unsqueeze(-1),
            None if miss_disc is None else miss_disc.unsqueeze(-1),
        )

        pred_cont, logits_disc = self.denoise(x_cont_t, z_cont_t, mask_cont, x_disc_t, z_disc_t, mask_disc, t)
        return Prediction(t, pred_cont, logits_disc, x_cont, x_disc, loss_mask_cont, loss_mask_disc)

    @staticmethod
    def _noise_latent(z0, gamma, mask, missing):
        """Forward marginal q(z_t | z_0, M_t); missing coordinates use the zero-signal limit."""
        gamma = gamma.to(z0.dtype)
        noisy = torch.sqrt(gamma) * z0 + torch.sqrt((1.0 - gamma).clamp_min(0.0)) * torch.randn_like(z0)
        z_t = torch.where(mask, noisy, z0)
        if missing is not None:
            z_t = torch.where(missing, torch.randn_like(z_t), z_t)
        return z_t
