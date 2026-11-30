# TagLab
# A semi-automatic segmentation tool
#
# Copyright(C) 2019
# Visual Computing Lab
# ISTI - Italian National Research Council
# All rights reserved.

# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License (http://www.gnu.org/licenses/gpl.txt)
# for more details.

"""
A vision transformer that reads the weights of DINOv2 (the variant with registers), published by Meta under the
Apache License 2.0: https://github.com/facebookresearch/dinov2. Only its weights are used.
"""

import torch
from torch import nn
from torch.nn import functional as F

PATCH = 14
REGISTERS = 4

# what the images are normalized with
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Attention(nn.Module):

    def __init__(self, dim, heads):
        super(Attention, self).__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):

    def __init__(self, dim):
        super(Mlp, self).__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class LayerScale(nn.Module):

    def __init__(self, dim):
        super(LayerScale, self).__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class Block(nn.Module):

    def __init__(self, dim, heads):
        super(Block, self).__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):

    def __init__(self, dim):
        super(PatchEmbed, self).__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=PATCH, stride=PATCH)

    def forward(self, x):
        return self.proj(x)


class VisionTransformer(nn.Module):

    def __init__(self, dim, heads, depth=12, positions=37):
        super(VisionTransformer, self).__init__()
        self.dim = dim
        self.positions = positions
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_tokens = nn.Parameter(torch.zeros(1, REGISTERS, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, dim))    # not used, but it is among the weights
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + positions * positions, dim))
        self.patch_embed = PatchEmbed(dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def positionsFor(self, rows, columns):

        pos = self.pos_embed[:, 1:].reshape(1, self.positions, self.positions, self.dim).permute(0, 3, 1, 2)
        if (rows, columns) != (self.positions, self.positions):
            # on the CPU: the GPU of a Mac does not do this kind of resizing
            device = pos.device
            pos = F.interpolate(pos.float().cpu(), size=(rows, columns), mode="bicubic", antialias=True,
                                align_corners=False).to(device)
        return pos.permute(0, 2, 3, 1).reshape(1, rows * columns, self.dim)

    def forward(self, x):
        """
        :param x: normalized images, whose sides are multiples of PATCH
        :returns: a vector for the whole image (B x dim), and one for each patch (B x rows x columns x dim)
        """
        x = self.patch_embed(x)
        b, _, rows, columns = x.shape
        x = x.flatten(2).transpose(1, 2) + self.positionsFor(rows, columns).to(x.dtype)
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(b, -1, -1)
        x = torch.cat((cls, self.register_tokens.expand(b, -1, -1), x), dim=1)

        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        return x[:, 0], x[:, 1 + REGISTERS:].reshape(b, rows, columns, self.dim)


def fromWeights(weights):
    """
    The network that the given weights are of.
    """
    dim = weights["cls_token"].shape[-1]
    depth = 1 + max(int(key.split(".")[1]) for key in weights if key.startswith("blocks."))
    positions = int(round((weights["pos_embed"].shape[1] - 1) ** 0.5))
    network = VisionTransformer(dim, dim // 64, depth, positions)
    network.load_state_dict(weights)
    return network
