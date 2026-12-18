"""Masking and latent-noise schedules, with the closed-form backward quantities."""

import math

import torch
import torch.nn as nn

EPS = 1e-4


def _cumulative(kind, T, floor):
    """Cumulative schedule from 1 at t=0 down to `floor` at t=T."""
    if kind == "linear":
        return torch.linspace(1.0, float(floor), steps=T + 1)
    if kind == "cosine":
        t = torch.arange(T + 1, dtype=torch.float64) / float(T)
        c = torch.cos((t + 0.008) / 1.008 * (math.pi / 2.0)) ** 2
        c = c / c[0].clamp_min(1e-4)
        return (float(floor) + (1.0 - float(floor)) * c).to(torch.float32)
    raise ValueError(f"Unknown schedule: {kind} (use: cosine | linear)")


class Schedules(nn.Module):
    """Cumulative keep probability `alpha_bar` and latent signal level `gamma_bar`.

    Both are indexed by the diffusion step t in {0, ..., T}; every method takes
    a batch of steps `t` of shape (B,) with values in {1, ..., T}.
    """

    def __init__(self, T, alpha_schedule="cosine", alpha_min=0.01, gamma_schedule="cosine", gamma_min=0.001):
        super().__init__()
        self.T = int(T)
        alpha_bar = _cumulative(alpha_schedule, self.T, alpha_min).clamp(0.0, 1.0)
        gamma_bar = _cumulative(gamma_schedule, self.T, gamma_min).clamp(0.0, 1.0)
        alpha_bar[0] = 1.0
        gamma_bar[0] = 1.0
        self.register_buffer("alpha_bar", alpha_bar, persistent=False)
        self.register_buffer("gamma_bar", gamma_bar, persistent=False)

    def sample_steps(self, batch_size):
        return torch.randint(1, self.T + 1, (batch_size,), device=self.alpha_bar.device)

    def reveal_keep(self, t):
        """Probabilities that a masked group is revealed / stays masked at step t."""
        alpha_t, alpha_prev = self.alpha_bar[t], self.alpha_bar[t - 1]
        denom = (1.0 - alpha_t).clamp_min(EPS)
        reveal = ((alpha_prev - alpha_t) / denom).clamp(0.0, 1.0)
        keep = ((1.0 - alpha_prev) / denom).clamp(0.0, 1.0)
        return reveal, keep

    def _latent_terms(self, t):
        """gamma_bar_{t-1}, the one-step signal factor gamma_t, and 1 - gamma_bar_t."""
        gamma_t, gamma_prev = self.gamma_bar[t], self.gamma_bar[t - 1]
        step = (gamma_t / gamma_prev.clamp_min(EPS)).clamp(0.0, 1.0)
        denom = (1.0 - gamma_t).clamp_min(EPS)
        return gamma_prev, step, denom

    def latent_posterior(self, z_t, z0, t):
        """Mean and variance of q(z_{t-1} | z_t, z_0) for a coordinate that stays masked."""
        gamma_prev, step, denom = (v.to(z_t.dtype) for v in self._latent_terms(t))
        coef_z0 = torch.sqrt(gamma_prev) * (1.0 - step) / denom
        coef_zt = torch.sqrt(step) * (1.0 - gamma_prev) / denom
        shape = (-1,) + (1,) * (z_t.dim() - 1)
        mean = coef_z0.view(shape) * z0 + coef_zt.view(shape) * z_t
        var = ((1.0 - gamma_prev) * (1.0 - step) / denom).clamp_min(0.0)
        return mean, var

    def path_weight(self, t):
        """Stabilized continuous path-matching weight: 2 * rho_reveal + rho_keep * A_t^2."""
        reveal, keep = self.reveal_keep(t)
        gamma_prev, step, denom = self._latent_terms(t)
        return 2.0 * reveal + keep * gamma_prev * (1.0 - step) ** 2 / denom**2
