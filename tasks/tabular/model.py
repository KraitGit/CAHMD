"""CAHMD predictor for tabular data: one token per feature, DiT backbone, per-feature heads."""

import torch
import torch.nn as nn

from src.backbone import DiTBackbone
from src.model import CAHMD


def _mlp(d_in, d_model):
    return nn.Sequential(nn.Linear(d_in, d_model), nn.SiLU(), nn.Linear(d_model, d_model))


class ContinuousEmbedder(nn.Module):
    """Token of a numerical feature: its value when unmasked, its latent z_t when masked."""

    def __init__(self, n_features, d_model):
        super().__init__()
        self.phi_obs = _mlp(1, d_model)
        self.phi_mask = _mlp(1, d_model)
        self.mask_emb = nn.Embedding(n_features, d_model)
        self.feat_emb = nn.Embedding(n_features, d_model)

    def forward(self, x_t, z_t, mask):
        masked = self.phi_mask(z_t.unsqueeze(-1)) + self.mask_emb.weight
        mask = mask.unsqueeze(-1).to(masked.dtype)
        return mask * masked + (1.0 - mask) * self.phi_obs(x_t.unsqueeze(-1)) + self.feat_emb.weight


class DiscreteEmbedder(nn.Module):
    """Token of a categorical feature: its category embedding when unmasked, its latent z_t when masked.

    All features share one embedding table; each feature owns `vocab_size + 1`
    consecutive rows, the last one being its [MASK] category.
    """

    def __init__(self, vocab_sizes, d_model):
        super().__init__()
        n_features = len(vocab_sizes)
        self.d_model = d_model
        self.emb_table = nn.Embedding(sum(v + 1 for v in vocab_sizes), d_model)
        nn.init.normal_(self.emb_table.weight, std=d_model**-0.5)
        offsets = torch.tensor([0] + [v + 1 for v in vocab_sizes[:-1]], dtype=torch.long).cumsum(0)
        self.register_buffer("offsets", offsets, persistent=False)
        self.phi_obs = _mlp(d_model, d_model)
        self.phi_mask = _mlp(d_model, d_model)
        self.mask_emb = nn.Embedding(n_features, d_model)
        self.feat_emb = nn.Embedding(n_features, d_model)

    def embed(self, tokens):
        """Clean latent e(x): category embedding rescaled to norm sqrt(d_model)."""
        z = self.emb_table(tokens + self.offsets)
        return z / (z.norm(dim=-1, keepdim=True) + 1e-6) * self.d_model**0.5

    def forward(self, x_t, z_t, mask):
        masked = self.phi_mask(z_t) + self.mask_emb.weight
        mask = mask.unsqueeze(-1).to(masked.dtype)
        return (1.0 - mask) * self.phi_obs(self.embed(x_t)) + mask * masked + self.feat_emb.weight


class TabularTransformer(CAHMD):
    def __init__(self, schedules, n_cont, vocab_sizes, d_model=64, n_layers=3, n_heads=4, dropout=0.0):
        super().__init__(schedules, n_cont, len(vocab_sizes), latent_dim=d_model)
        self.backbone = DiTBackbone(d_model, n_layers, n_heads, dropout)

        if self.n_cont > 0:
            self.cont_embedder = ContinuousEmbedder(self.n_cont, d_model)
            self.head_weight = nn.Parameter(torch.empty(self.n_cont, d_model))
            self.head_bias = nn.Parameter(torch.zeros(self.n_cont))
            nn.init.xavier_uniform_(self.head_weight)

        if self.n_disc > 0:
            sizes = torch.tensor(vocab_sizes, dtype=torch.long)
            n_classes = int(sizes.max()) + 1  # widest feature plus its [MASK] category
            self.disc_embedder = DiscreteEmbedder(list(vocab_sizes), d_model)
            self.disc_head_weight = nn.Parameter(torch.empty(self.n_disc, d_model, n_classes))
            self.disc_head_bias = nn.Parameter(torch.zeros(self.n_disc, n_classes))
            nn.init.xavier_uniform_(self.disc_head_weight)
            class_ids = torch.arange(n_classes).view(1, -1)
            self.mask_tokens = sizes
            self.register_buffer("class_exists", class_ids <= sizes.view(-1, 1), persistent=False)
            self.register_buffer("allowed_tokens", class_ids < sizes.view(-1, 1), persistent=False)

    def embed_tokens(self, tokens):
        if self.n_disc == 0:
            return super().embed_tokens(tokens)
        return self.disc_embedder.embed(tokens)

    def denoise(self, x_cont, z_cont, mask_cont, x_disc, z_disc, mask_disc, t):
        batch = t.shape[0]
        tokens = []
        if self.n_cont > 0:
            tokens.append(self.cont_embedder(x_cont, z_cont, mask_cont))
        if self.n_disc > 0:
            tokens.append(self.disc_embedder(x_disc, z_disc, mask_disc))
        h = self.backbone(torch.cat(tokens, dim=1), t, self.schedules.T)

        pred_cont = h.new_zeros((batch, 0))
        logits_disc = h.new_zeros((batch, 0, 0))
        if self.n_cont > 0:
            pred_cont = torch.einsum("bnd,nd->bn", h[:, : self.n_cont], self.head_weight) + self.head_bias
        if self.n_disc > 0:
            logits_disc = torch.einsum("bnd,ndv->bnv", h[:, self.n_cont :], self.disc_head_weight) + self.disc_head_bias
            logits_disc = logits_disc.masked_fill(~self.class_exists, torch.finfo(logits_disc.dtype).min)
        return pred_cont, logits_disc
