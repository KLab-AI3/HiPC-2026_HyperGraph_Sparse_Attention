"""Multi-scale reference with 2-D sliding windows and a learned global token."""

import torch
from torch import nn

from . import layouts
from .vision import Mixer, Pyramid, grid_image, grid_tokens, mlp


def patterns(h, w, block, radius):
    return {f"window2d-{h}x{w}-{radius}": lambda: layouts.vision_window(h, w, block, radius)}


class WindowStage(nn.Module):
    def __init__(self, width, heads, depth, options):
        super().__init__()
        self.radius = options["radius"]
        self.token = nn.Parameter(torch.empty(1, 1, width))
        nn.init.trunc_normal_(self.token, std=0.02)
        self.units = nn.ModuleList(
            nn.ModuleList([Mixer(width, heads), mlp(width)]) for _ in range(depth)
        )

    def forward(self, feature, router):
        h, w = feature.shape[-2:]
        entry = next(iter(patterns(h, w, router.block, self.radius).items()))
        x = torch.cat((self.token.expand(feature.size(0), -1, -1), grid_tokens(feature)), 1)
        for mix, ff in self.units:
            x = mix(x, router, entry)
            x = x + ff(x)
        return grid_image(x[:, 1:], h, w), x[:, 0]


class VisionLongformer(Pyramid):
    def __init__(self, router, options):
        super().__init__(router, options, WindowStage)
