"""DiT-style Transformer backbone conditioned on the diffusion step."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeMLP(nn.Module):
    """Embed the normalized step t / T."""

    def __init__(self, d_model, hidden_mult=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, hidden_mult * d_model), nn.SiLU(), nn.Linear(hidden_mult * d_model, d_model))

    def forward(self, t, T):
        return self.net(t.to(torch.float32).view(-1, 1) / float(T))


class AdaLNBlock(nn.Module):
    """Transformer block whose LayerNorm shift / scale and residual gates come from the step embedding."""

    def __init__(self, d_model, n_heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.n_heads = n_heads
        self.dropout = float(dropout)
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.attn_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-5)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(approximate="tanh"),
            nn.Dropout(self.dropout),
            nn.Linear(mlp_ratio * d_model, d_model),
            nn.Dropout(self.dropout),
        )
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, t_emb):
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
            v.unsqueeze(1) for v in self.adaLN_modulation(t_emb).chunk(6, dim=1)
        )
        B, N, D = x.shape
        h = self.norm1(x) * (1.0 + scale_attn) + shift_attn
        q, k, v = self.qkv(h).reshape(B, N, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        # Center keys and values for numerical stability in BF16 attention.
        # With dropout, center only keys to preserve the attention output.
        dropout_p = self.dropout if self.training else 0.0
        k32 = k.float()
        k = (k32 - k32.mean(dim=-2, keepdim=True)).to(k.dtype)
        if dropout_p == 0.0:
            v32 = v.float()
            v_mean = v32.mean(dim=-2, keepdim=True)
            v = (v32 - v_mean).to(v.dtype)
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        if dropout_p == 0.0:
            h = h + v_mean
        x = x + gate_attn * self.attn_proj(h.transpose(1, 2).reshape(B, N, D))
        h = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        return x + gate_mlp * self.mlp(h)


class DiTBackbone(nn.Module):
    """Stack of AdaLN blocks over a token sequence (B, N, d_model)."""

    def __init__(self, d_model, n_layers, n_heads, dropout=0.0):
        super().__init__()
        self.time_mlp = TimeMLP(d_model)
        self.blocks = nn.ModuleList([AdaLNBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-5)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

    def forward(self, tokens, t, T):
        t_emb = self.time_mlp(t, T)
        for block in self.blocks:
            tokens = block(tokens, t_emb)
        shift, scale = self.final_adaLN(t_emb).chunk(2, dim=1)
        return self.final_norm(tokens) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
