"""
Causal transformer for token sequences: Karpathy's minGPT with every LayerNorm a
TrainableLayerNorm and attention written out op by op (explicit softmax).

  embed : token embedding + learned positions
  blocks: x + Attn(LN x) (causal), x + MLP(LN x) with MLP dim -> 4 dim -> dim
  head  : final LN, linear head without bias
  init  : minGPT's normal(0, 0.02), out projections 0.02 / sqrt(2 depth), zero biases

    Transformer(vocab=3, out_dim=3, out_positions=6, max_len=11)
"""

import math

import torch
import torch.nn as nn

from eos_decay.architectures._layers import ACTIVATIONS, TrainableLayerNorm


class CausalAttention(nn.Module):
    def __init__(self, dim, heads, max_len, dtype):
        super().__init__()
        self.heads = heads
        self.norm = TrainableLayerNorm(dim, dtype=dtype)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.register_buffer("mask", torch.ones(max_len, max_len).tril().bool())

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2) for t in (q, k, v))
        att = q @ k.transpose(-1, -2) / math.sqrt(D // self.heads)
        att = torch.softmax(att.masked_fill(~self.mask[:T, :T], float("-inf")), dim=-1)
        return self.proj((att @ v).transpose(1, 2).reshape(B, T, D))


class MLPBlock(nn.Module):
    def __init__(self, dim, activation, dtype):
        super().__init__()
        self.net = nn.Sequential(TrainableLayerNorm(dim, dtype=dtype), nn.Linear(dim, 4 * dim),
                                 ACTIVATIONS[activation](), nn.Linear(4 * dim, dim))

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    """Takes (B, T) integer tokens; returns the logits at the last out_positions
    positions, flattened to (B * out_positions, out_dim) (see tasks.sorting)."""

    def __init__(self, vocab, out_dim, out_positions, max_len=None, dim=64, depth=2, heads=2,
                 activation="gelu", dtype=torch.float64):
        super().__init__()
        max_len = max_len or 2 * out_positions - 1
        self.out_positions = out_positions
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList([nn.ModuleList([CausalAttention(dim, heads, max_len, dtype),
                                                    MLPBlock(dim, activation, dtype)])
                                     for _ in range(depth)])
        self.norm = TrainableLayerNorm(dim, dtype=dtype)
        self.head = nn.Linear(dim, out_dim, bias=False)
        with torch.no_grad():
            for name, m in self.named_modules():
                if isinstance(m, (nn.Linear, nn.Embedding)):
                    std = 0.02 / math.sqrt(2 * depth) if name.endswith(("proj", "net.3")) else 0.02
                    m.weight.normal_(0.0, std)
                    if getattr(m, "bias", None) is not None:
                        m.bias.zero_()
        self.to(dtype)

    def forward(self, x):
        T = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device))
        for attn, mlp in self.blocks:
            h = h + attn(h)
            h = h + mlp(h)
        logits = self.head(self.norm(h)[:, -self.out_positions:])
        return logits.reshape(-1, logits.shape[-1])


# The transformers used in experiments, by name: {"arch": "transformer", "preset": <name>}.
PRESETS = {
    # minGPT at Damian et al.'s sequence-model size: 2 layers, dim 64, 2 heads, GELU.
    "sorting": dict(dim=64, depth=2, heads=2, activation="gelu"),
}
