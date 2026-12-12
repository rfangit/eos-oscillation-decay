"""
Vision transformer: central flows' ViT, i.e. lucidrains' SimpleViT with every
LayerNorm a TrainableLayerNorm, written out op-by-op (explicit softmax attention).

  patch embed : LN(patch_dim) -> Linear -> LN(dim), plus fixed 2-D sin/cos positions
  depth blocks: x + Attn(LN x), x + MLP(LN x); qkv / out projections without bias
  head        : final LN, mean pool over patches, linear head scaled by init_scale

    ViT(out_dim=4)                                  # depth 3, dim 64, 8 heads x 64
    ViT(out_dim=4, dim=32, heads=4, dim_head=16)    # far fewer parameters

Defaults follow the central-flows paper (depth 3, head x0.5). dim_head = 64 as in
SimpleViT, so the attention inner width is heads * dim_head = 512, 8x dim.
"""

import torch
import torch.nn as nn

from eos_decay.architectures._layers import ACTIVATIONS, TrainableLayerNorm


def posemb_sincos_2d(h, w, dim, temperature=10000.0, dtype=torch.float64):
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    omega = 1.0 / temperature ** (torch.arange(dim // 4) / (dim // 4 - 1))
    y = y.flatten()[:, None] * omega[None, :]
    x = x.flatten()[:, None] * omega[None, :]
    return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), dim=1).to(dtype)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, dtype):
        super().__init__()
        inner = heads * dim_head
        self.heads, self.scale = heads, dim_head ** -0.5
        self.norm = TrainableLayerNorm(dim, dtype=dtype)
        self.to_qkv = nn.Linear(dim, 3 * inner, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=False)

    def forward(self, x):
        B, N, _ = x.shape
        q, k, v = self.to_qkv(self.norm(x)).chunk(3, dim=-1)
        q, k, v = (t.view(B, N, self.heads, -1).transpose(1, 2) for t in (q, k, v))
        attn = torch.softmax(q @ k.transpose(-1, -2) * self.scale, dim=-1)
        return self.to_out((attn @ v).transpose(1, 2).reshape(B, N, -1))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden, activation, dtype):
        super().__init__()
        self.net = nn.Sequential(TrainableLayerNorm(dim, dtype=dtype), nn.Linear(dim, hidden),
                                 ACTIVATIONS[activation](), nn.Linear(hidden, dim))

    def forward(self, x):
        return self.net(x)


class ViT(nn.Module):
    """Takes (n, in_ch, H, W) images or flat (n, in_ch*H*W) rows."""

    def __init__(self, out_dim=4, image_size=32, patch=4, dim=64, depth=3, heads=8,
                 dim_head=64, mlp_dim=256, activation="gelu", init_scale=0.5, in_ch=3,
                 dtype=torch.float64):
        super().__init__()
        self.patch, self.in_ch, self.image_size = patch, in_ch, image_size
        g, patch_dim = image_size // patch, in_ch * patch * patch
        self.to_patch_embedding = nn.Sequential(
            TrainableLayerNorm(patch_dim, dtype=dtype), nn.Linear(patch_dim, dim),
            TrainableLayerNorm(dim, dtype=dtype))
        self.register_buffer("pos_embedding", posemb_sincos_2d(g, g, dim, dtype=dtype))
        self.layers = nn.ModuleList([
            nn.ModuleList([Attention(dim, heads, dim_head, dtype),
                           FeedForward(dim, mlp_dim, activation, dtype)])
            for _ in range(depth)])
        self.norm = TrainableLayerNorm(dim, dtype=dtype)
        self.linear_head = nn.Linear(dim, out_dim)
        with torch.no_grad():
            self.linear_head.weight.mul_(init_scale)
            self.linear_head.bias.mul_(init_scale)
        self.to(dtype)

    def _patchify(self, x):
        """b c (h p1) (w p2) -> b (h w) (p1 p2 c)"""
        B, C, H, W = x.shape
        p = self.patch
        x = x.view(B, C, H // p, p, W // p, p).permute(0, 2, 4, 3, 5, 1)
        return x.reshape(B, (H // p) * (W // p), p * p * C)

    def forward(self, x):
        if x.dim() == 2:
            x = x.view(x.size(0), self.in_ch, self.image_size, self.image_size)
        x = self.to_patch_embedding(self._patchify(x)) + self.pos_embedding
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.linear_head(self.norm(x).mean(dim=1))


# The ViTs used in experiments, by name: {"arch": "vit", "preset": <name>}.
PRESETS = {
    # Central flows' SimpleViT for CIFAR: 4x4 patches (64 tokens), depth 3, dim 64,
    # 8 heads of 64, MLP 256, GELU, output layer x0.5 at init.
    "cifar": dict(patch=4, dim=64, depth=3, heads=8, dim_head=64, mlp_dim=256,
                  activation="gelu", init_scale=0.5),
    # The same ViT at Damian et al.'s transformer size (2 layers, dim 64, 2 heads),
    # with heads of 32 and MLP 128: ~70k parameters instead of ~500k.
    "cifar_small": dict(patch=4, dim=64, depth=2, heads=2, dim_head=32, mlp_dim=128,
                        activation="gelu", init_scale=0.5),
}
