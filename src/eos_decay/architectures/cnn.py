"""
Conv net for square images. Defaults follow Damian et al.'s EOS-main CNN: two
3x3 convs of 32 channels, swish (SiLU), 2x2 average pooling, a linear head, no
hidden FC layer; PyTorch's default weight init, zero biases.

    CNN(out_dim=4)                                                              # EOS-main CNN
    CNN(channels=(32, 64, 128, 128), hidden=(128,), activation="gelu")          # cnn4_fc128
"""

import torch
import torch.nn as nn

from eos_decay.architectures._layers import ACTIVATIONS

POOLS = {"max": nn.MaxPool2d, "avg": nn.AvgPool2d}


class CNN(nn.Module):
    """(conv 3x3 - activation - pool 2x2) per entry of `channels`, then (linear -
    activation) per entry of `hidden`, then a linear head. Takes (n, in_ch, H, W)
    images, or flat (n, in_ch*H*W) rows reshaped to square images.

    bias      : bias on the convs and hidden layers (the head always has one).
    zero_bias : zero every bias at init.
    init_scale: multiplies every conv/linear weight at init.
    """

    def __init__(self, out_dim=10, channels=(32, 32), hidden=(), in_ch=3, size=32,
                 activation="silu", pool="avg", bias=True, zero_bias=True,
                 init_scale=1.0, dtype=torch.float64):
        super().__init__()
        act = ACTIVATIONS[activation]
        self.in_ch, self.size = in_ch, size
        blocks, c = [], in_ch
        for c_out in channels:
            blocks += [nn.Conv2d(c, c_out, 3, padding=1, bias=bias), act(), POOLS[pool](2)]
            c = c_out
        self.features = nn.Sequential(*blocks)
        spatial = size // 2 ** len(channels)
        fc, d = [], c * spatial * spatial
        for w in hidden:
            fc += [nn.Linear(d, w, bias=bias), act()]
            d = w
        self.fc = nn.Sequential(*fc)
        self.head = nn.Linear(d, out_dim)
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    m.weight.mul_(init_scale)
                    if m.bias is not None and zero_bias:
                        m.bias.zero_()
        self.to(dtype)

    def forward(self, x):
        if x.dim() == 2:
            x = x.view(x.size(0), self.in_ch, self.size, self.size)
        return self.head(self.fc(self.features(x).flatten(1)))


# The CNNs used in experiments, by name: {"arch": "cnn", "preset": <name>}.
PRESETS = {
    # EOS-main's CIFAR CNN (two 3x3 convs of 32, 2x2 average pooling, linear head,
    # zero biases) with GELU in place of swish.
    "cifar": dict(channels=(32, 32), hidden=(), activation="gelu", pool="avg"),
}
