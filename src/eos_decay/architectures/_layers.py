"""
Layers shared by the builders.

The Hessian is taken through the model, so the activation's second derivative is
part of the measured curvature: relu / leaky_relu contribute nothing to it, elu
is only C^1. LayerNorm is written from plain ops because the fused kernel's
higher derivatives are wrong.
"""

import torch
import torch.nn as nn

ACTIVATIONS = {
    "identity":   nn.Identity,
    "tanh":       nn.Tanh,
    "gelu":       nn.GELU,
    "gelu_tanh":  lambda: nn.GELU(approximate="tanh"),
    "silu":       nn.SiLU,
    "softplus":   nn.Softplus,
    "sigmoid":    nn.Sigmoid,
    "elu":        nn.ELU,
    "relu":       nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
}


class TrainableLayerNorm(nn.Module):
    """LayerNorm with unbiased std and eps added to the std (central flows)."""

    def __init__(self, features, eps=1e-6, dtype=torch.float64):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(features, dtype=dtype))
        self.beta = nn.Parameter(torch.zeros(features, dtype=dtype))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta
