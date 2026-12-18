"""Regional self-attention followed by region-to-local attention at each stage."""

from math import ceil

import torch
from torch import nn
from torch.nn import functional as F

from . import layouts
from .vision import Mixer, Pyramid, grid_image, grid_tokens, mlp


def patterns(h, w, block, region):
    n = ceil(h / region) * ceil(w / region)
    return {
        f"regional-{n}": lambda: layouts.full(n, n, block),
        f"local-{h}x{w}-{region}": lambda: layouts.regional_local(h, w, block, region),
    }


class RegionStage(nn.Module):
    def __init__(self, width, heads, depth, options):
        super().__init__()
        self.region = options["region"]
        self.project = nn.Linear(width, width)
        self.units = nn.ModuleList(
            nn.ModuleList([Mixer(width, heads), mlp(width)]) for _ in range(depth)
        )

    def forward(self, feature, router):
        h, w = feature.shape[-2:]
        global_site, local_site = patterns(h, w, router.block, self.region).items()
        regional = self.project(
            grid_tokens(
                F.avg_pool2d(
                    feature,
                    self.region,
                    stride=self.region,
                    ceil_mode=True,
                    count_include_pad=False,
                )
            )
        )
        local = grid_tokens(feature)
        nr = regional.size(1)
        for mix, ff in self.units:
            regional = mix(regional, router, global_site)
            x = mix(torch.cat((regional, local), 1), router, local_site)
            x = x + ff(x)
            regional, local = x[:, :nr], x[:, nr:]
        return grid_image(local, h, w), regional.mean(1)


class RegionViT(Pyramid):
    def __init__(self, router, options):
        super().__init__(router, options, RegionStage)
