"""Causal multi-head self-attention for the Nepali GPT model.

Defaults: d_model = 768, n_heads = 12, so each head works in 64 dimensions.

Usage:
    attn = MultiHeadAttention(d_model=768, n_heads=12, context_length=1024)
    y = attn(x)  # x: (batch, seq_len, 768) -> y: (batch, seq_len, 768)

Run this file to check shapes and causality:  python src/attention.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        context_length: int = 1024,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads  # 768 / 12 = 64
        self.context_length = context_length
        self.dropout = dropout

        # One projection produces queries, keys and values for all heads at once.
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        # Mixes the concatenated head outputs back into d_model.
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        if t > self.context_length:
            raise ValueError(f"sequence length {t} exceeds context_length {self.context_length}")

        # (b, t, 3*c) -> three tensors of (b, t, c)
        q, k, v = self.qkv(x).split(self.d_model, dim=2)

        # Split into heads: (b, t, c) -> (b, n_heads, t, head_dim)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        # softmax(QK^T / sqrt(head_dim)) V, with a causal mask so token i
        # only attends to tokens 0..i. Uses the fused kernel when available.
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        # Merge heads: (b, n_heads, t, head_dim) -> (b, t, c)
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_dropout(self.out_proj(y))


if __name__ == "__main__":
    torch.manual_seed(0)
    attn = MultiHeadAttention(d_model=768, n_heads=12, context_length=1024)
    attn.eval()

    x = torch.randn(2, 16, 768)
    y = attn(x)
    print(f"input  {tuple(x.shape)}")
    print(f"output {tuple(y.shape)}")
    print(f"heads {attn.n_heads} x head_dim {attn.head_dim}")
    print(f"params {sum(p.numel() for p in attn.parameters()):,}")

    # Causality: changing a later token must not change earlier outputs.
    x2 = x.clone()
    x2[:, 10:] = torch.randn_like(x2[:, 10:])
    same = torch.allclose(attn(x2)[:, :10], y[:, :10], atol=1e-6)
    print(f"causal mask ok: {same}")
