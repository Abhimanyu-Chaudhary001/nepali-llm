"""GPT-2 transformer block.

Pre-norm layout, as in GPT-2:
    x = x + attn(ln_1(x))
    x = x + mlp(ln_2(x))

Defaults match GPT-2 small: d_model = 768, n_heads = 12, MLP hidden size 4 * 768 = 3072.

Usage:
    block = TransformerBlock(d_model=768, n_heads=12, context_length=1024)
    y = block(x)  # x: (batch, seq_len, 768) -> y: (batch, seq_len, 768)

Run this file to check shapes and causality:  python src/transformer_block.py
"""

import torch
import torch.nn as nn

from attention import MultiHeadAttention


class FeedForward(nn.Module):
    """Position-wise MLP: Linear(768 -> 3072) -> GELU -> Linear(3072 -> 768)."""

    def __init__(self, d_model: int = 768, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        self.fc = nn.Linear(d_model, 4 * d_model, bias=bias)
        self.gelu = nn.GELU(approximate="tanh")  # GPT-2 uses the tanh approximation
        self.proj = nn.Linear(4 * d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(self.gelu(self.fc(x))))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 768,
        n_heads: int = 12,
        context_length: int = 1024,
        dropout: float = 0.0,
        bias: bool = True,  # GPT-2 has biases in its linear layers and layer norms
    ):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model, bias=bias)
        self.attn = MultiHeadAttention(d_model, n_heads, context_length, dropout, bias)
        self.ln_2 = nn.LayerNorm(d_model, bias=bias)
        self.mlp = FeedForward(d_model, dropout, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))  # tokens exchange information
        x = x + self.mlp(self.ln_2(x))   # each token is processed on its own
        return x


if __name__ == "__main__":
    torch.manual_seed(0)
    block = TransformerBlock(d_model=768, n_heads=12, context_length=1024)
    block.eval()

    x = torch.randn(2, 16, 768)
    y = block(x)
    print(f"input  {tuple(x.shape)}")
    print(f"output {tuple(y.shape)}")
    print(f"params {sum(p.numel() for p in block.parameters()):,}")

    # Causality: changing a later token must not change earlier outputs.
    x2 = x.clone()
    x2[:, 10:] = torch.randn_like(x2[:, 10:])
    same = torch.allclose(block(x2)[:, :10], y[:, :10], atol=1e-5)
    print(f"causal mask ok: {same}")
