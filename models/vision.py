"""Building blocks shared by the two hierarchical vision reference models."""

from torch import nn
from torch.nn import functional as F


def grid_tokens(x):
    return x.flatten(2).transpose(1, 2)


def grid_image(x, h, w):
    return x.transpose(1, 2).reshape(x.size(0), x.size(-1), h, w)


class Mixer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads:
            raise ValueError("stage width must be divisible by the number of heads")
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x, router, entry):
        b, n, d = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        site, builder = entry
        y = router(site, builder, q, k, v)
        return x + self.proj(y.transpose(1, 2).reshape(b, n, d))


def mlp(width):
    return nn.Sequential(
        nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
    )


class Pyramid(nn.Module):
    """Convolutional patch embedding and learned 2x spatial downsampling."""

    def __init__(self, router, options, stage):
        super().__init__()
        if router.method == "native":
            raise ValueError("the vision references support full, rowwise and sdpa")
        self.router = router
        self.settings = options
        widths = options["widths"]
        heads = options["heads"]
        depths = options["depths"]
        if not len(widths) == len(heads) == len(depths) or not widths or min(depths) < 1:
            raise ValueError("supply one positive depth, width and head count per stage")
        self.steps = nn.ModuleList()
        self.pos = nn.ModuleList()
        self.stages = nn.ModuleList()
        channels = 3
        for i, (width, head, depth) in enumerate(zip(widths, heads, depths)):
            step = options["patch"] if i == 0 else 2
            self.steps.append(nn.Conv2d(channels, width, kernel_size=step, stride=step))
            self.pos.append(nn.Conv2d(width, width, 3, padding=1, groups=width))
            self.stages.append(stage(width, head, depth, options))
            channels = width
        self.norm = nn.LayerNorm(channels)
        self.classifier = nn.Linear(channels, options["classes"])

    def forward(self, image):
        x = image
        for down, pos, stage in zip(self.steps, self.pos, self.stages):
            step = down.stride[0]
            x = down(F.pad(x, (0, (-x.size(-1)) % step, 0, (-x.size(-2)) % step)))
            x = x + pos(x)
            x, summary = stage(x, self.router)
        return self.classifier(self.norm(summary))
