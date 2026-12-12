"""
Fully-connected net. Defaults follow Damian et al.'s EOS-main MLP: two hidden
layers of 200, swish (SiLU), PyTorch's default weight init (uniform
+-1/sqrt(fan_in)), zero biases.

    mlp(in_dim=3072, out_dim=4)                                     # EOS-main MLP
    mlp(widths=(50,), activation="tanh", init_scale=0.3, zero_bias=False)   # chebyshev-3-20
"""

import torch
import torch.nn as nn

from eos_decay.architectures._layers import ACTIVATIONS


def mlp(widths=(200, 200), in_dim=1, out_dim=1, activation="silu", bias=True,
        zero_bias=True, init_scale=1.0, dtype=torch.float64):
    """init_scale multiplies every weight (and bias, unless zeroed) after
    PyTorch's default init."""
    act = ACTIVATIONS[activation]
    layers, d = [], in_dim
    for w in widths:
        layers += [nn.Linear(d, w, bias=bias), act()]
        d = w
    layers.append(nn.Linear(d, out_dim, bias=bias))
    net = nn.Sequential(*layers)
    with torch.no_grad():
        for m in net:
            if isinstance(m, nn.Linear):
                m.weight.mul_(init_scale)
                if m.bias is not None and zero_bias:
                    m.bias.zero_()
                elif m.bias is not None:
                    m.bias.mul_(init_scale)
    return net.to(dtype)


# The MLPs used in experiments, by name: {"arch": "mlp", "preset": <name>}.
PRESETS = {
    # Cohen et al.'s fc-tanh for chebyshev-3-20: PyTorch default biases, all weights x0.3.
    "chebyshev_tanh": dict(widths=(50,), activation="tanh", init_scale=0.3, zero_bias=False),
    # The same with GELU.
    "chebyshev_gelu": dict(widths=(50,), activation="gelu", init_scale=0.3, zero_bias=False),
    # EOS-main's CIFAR MLP (200-200, zero biases) with the activation varied.
    "cifar_tanh": dict(widths=(200, 200), activation="tanh"),
    "cifar_gelu": dict(widths=(200, 200), activation="gelu"),
}
