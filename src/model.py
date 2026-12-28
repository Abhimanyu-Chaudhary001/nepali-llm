"""Full GPT-2 model for Nepali.

    token ids -> token embedding + position embedding
              -> 6 x TransformerBlock
              -> final layer norm
              -> output layer (scores for every token in the vocabulary)

Same architecture as GPT-2, at a smaller size that trains in about an hour per
epoch on a laptop: 6 layers, 6 heads (64 dimensions each), d_model 384, context
256, about 17M parameters. The vocabulary is the Nepali tokenizer's 16,000 tokens.

GPT-2 small is GPTConfig(context_length=1024, n_layers=12, n_heads=12, d_model=768),
about 98M parameters with this vocabulary.

Usage:
    model = GPT(GPTConfig())
    logits, loss = model(idx, targets)       # idx, targets: (batch, seq_len) token ids
    out = model.generate(idx, max_new_tokens=50)

Run this file to check shapes, the loss at initialization and generation:
    python src/model.py
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_block import TransformerBlock


@dataclass
class GPTConfig:
    vocab_size: int = 16000      # tokens/meta.json
    context_length: int = 256    # longest sequence the model accepts (97% of documents are shorter)
    n_layers: int = 6
    n_heads: int = 6             # head size = d_model / n_heads = 64
    d_model: int = 384
    dropout: float = 0.0
    bias: bool = True


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.context_length, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(config.d_model, config.n_heads, config.context_length,
                             config.dropout, config.bias)
            for _ in range(config.n_layers)
        )
        self.ln_f = nn.LayerNorm(config.d_model, bias=config.bias)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying, as in GPT-2: the output layer reuses the token embedding matrix.
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2: scale the layers that write into the residual stream by 1/sqrt(2 * n_layers),
        # so the residual stream does not grow as more blocks are stacked.
        for name, p in self.named_parameters():
            if name.endswith("attn.out_proj.weight") or name.endswith("mlp.proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, include_pos_emb: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())  # tied weights are counted once
        if not include_pos_emb:
            n -= self.pos_emb.weight.numel()
        return n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        b, t = idx.shape
        if t > self.config.context_length:
            raise ValueError(f"sequence length {t} exceeds context_length {self.config.context_length}")

        pos = torch.arange(t, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))  # (b, t, d_model)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (b, t, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """Sample max_new_tokens tokens after idx (batch, seq_len). Stops early at eos_id (batch size 1)."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.context_length:]  # keep within the context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and idx.size(0) == 1 and next_id.item() == eos_id:
                break
        return idx


if __name__ == "__main__":
    torch.manual_seed(0)
    config = GPTConfig()
    model = GPT(config)
    print(f"params {model.num_params():,} ({model.num_params() / 1e6:.1f}M)")

    idx = torch.randint(0, config.vocab_size, (2, 64))
    targets = torch.randint(0, config.vocab_size, (2, 64))
    logits, loss = model(idx, targets)
    print(f"input  {tuple(idx.shape)}")
    print(f"logits {tuple(logits.shape)}")
    # An untrained model should be close to guessing uniformly: loss ~ ln(vocab_size).
    print(f"loss {loss.item():.3f} (expected about ln({config.vocab_size}) = {math.log(config.vocab_size):.3f})")

    model.eval()
    out = model.generate(idx[:1, :5], max_new_tokens=10, top_k=50)
    print(f"generate {tuple(idx[:1, :5].shape)} -> {tuple(out.shape)}")
