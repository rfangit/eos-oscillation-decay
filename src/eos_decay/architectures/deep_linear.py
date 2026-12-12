"""
Deep linear network: a product of bias-free linear layers, f(x) = W_L ... W_1 x.

    deep_linear(in_dim=5, out_dim=5, width=5, hidden_layers=3, init_std=0.05)

`hidden_layers` counts the hidden representations, so there are hidden_layers + 1
weight matrices. Every entry is drawn i.i.d. N(0, init_std^2); a small init_std
gives the small-initialization (saddle-to-saddle, incremental learning) regime.
"""

import torch
import torch.nn as nn


def deep_linear(in_dim=5, out_dim=5, width=5, hidden_layers=3, init_std=0.05,
                dtype=torch.float64):
    dims = [in_dim] + [width] * hidden_layers + [out_dim]
    net = nn.Sequential(*[nn.Linear(a, b, bias=False) for a, b in zip(dims[:-1], dims[1:])])
    with torch.no_grad():
        for m in net:
            m.weight.normal_(0.0, init_std)
    return net.to(dtype)


# {"arch": "deep_linear", "preset": <name>}
PRESETS = {
    # 5x5 deep linear network, 3 hidden layers (4 weight matrices), small init.
    "5x5_3h": dict(width=5, hidden_layers=3, init_std=0.05),
}
