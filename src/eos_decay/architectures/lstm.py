"""
LSTM language model for token sequences: embedding, LSTM layers, linear head.

The cell is written out op by op (PyTorch's LSTM gate equations and default
init), since cuDNN's fused nn.LSTM has no double backward and the HVPs and
grad S differentiate through the gradient.

    LSTM(vocab=3, out_dim=3, out_positions=6)       # sorting: 1 layer, hidden 64
"""

import math

import torch
import torch.nn as nn


class LSTMLayer(nn.Module):
    """One LSTM layer, gates (i, f, g, o) as in nn.LSTM, zero initial state,
    weights uniform +-1/sqrt(hidden) (nn.LSTM's init)."""

    def __init__(self, in_dim, hidden, dtype=torch.float64):
        super().__init__()
        self.hidden = hidden
        self.w_ih = nn.Parameter(torch.empty(4 * hidden, in_dim, dtype=dtype))
        self.w_hh = nn.Parameter(torch.empty(4 * hidden, hidden, dtype=dtype))
        self.b_ih = nn.Parameter(torch.empty(4 * hidden, dtype=dtype))
        self.b_hh = nn.Parameter(torch.empty(4 * hidden, dtype=dtype))
        bound = 1.0 / math.sqrt(hidden)
        for p in self.parameters():
            nn.init.uniform_(p, -bound, bound)

    def forward(self, x):
        """(B, T, in_dim) -> (B, T, hidden)."""
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden)
        c = x.new_zeros(B, self.hidden)
        pre = x @ self.w_ih.T + self.b_ih + self.b_hh       # input part of every step at once
        out = []
        for t in range(T):
            i, f, g, o = (pre[:, t] + h @ self.w_hh.T).chunk(4, dim=-1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
            h = torch.sigmoid(o) * torch.tanh(c)
            out.append(h)
        return torch.stack(out, dim=1)


class LSTM(nn.Module):
    """Takes (B, T) integer tokens; returns the logits at the last out_positions
    positions, flattened to (B * out_positions, out_dim) (see tasks.sorting)."""

    def __init__(self, vocab, out_dim, out_positions, embed=64, hidden=64, layers=1,
                 dtype=torch.float64):
        super().__init__()
        self.out_positions = out_positions
        self.embed = nn.Embedding(vocab, embed)
        self.layers = nn.ModuleList([LSTMLayer(embed if i == 0 else hidden, hidden, dtype)
                                     for i in range(layers)])
        self.head = nn.Linear(hidden, out_dim)
        self.to(dtype)

    def forward(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        logits = self.head(h[:, -self.out_positions:])
        return logits.reshape(-1, logits.shape[-1])


# The LSTMs used in experiments, by name: {"arch": "lstm", "preset": <name>}.
PRESETS = {
    # One layer of 64 (Damian et al.'s sequence-model width).
    "sorting": dict(embed=64, hidden=64, layers=1),
}
