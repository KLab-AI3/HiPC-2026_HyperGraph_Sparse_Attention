"""Deterministic block-level workloads for operator experiments."""

from math import ceil
from random import Random

from .layout import BlockCSR


def language(name, length, block=32, radius=1, globals_=1, random_blocks=3, seed=17):
    if name not in {"longformer", "bigbird"}:
        raise ValueError(name)
    if min(radius, globals_, random_blocks) < 0:
        raise ValueError("negative pattern size")
    rng = Random(seed)
    n = ceil(length / block)
    global_ids = set(range(min(globals_, n)))

    def row(i):
        if i in global_ids:
            return range(n)
        keys = global_ids | set(range(max(0, i - radius), min(i + radius + 1, n)))
        if name == "bigbird":
            target = min(n, len(keys) + random_blocks)
            while len(keys) < target:
                keys.add(rng.randrange(n))
        return sorted(keys)

    return BlockCSR.from_rows((row(i) for i in range(n)), nq=length, nk=length, bq=block, bk=block)


def vision(name, resolution, block=32, patch=8, radius=1, region=2):
    """Row-major patches. Locality is defined on a grid of *blocks*."""
    if name not in {"vision_longformer", "regionvit"}:
        raise ValueError(name)
    if min(resolution, patch, block, region) <= 0 or radius < 0:
        raise ValueError("invalid vision configuration")
    side = ceil(resolution / patch)
    length = side * side
    n = ceil(length / block)
    width = ceil(n**0.5)

    def row(i):
        y, x = divmod(i, width)
        if name == "vision_longformer":
            if i == 0:
                return range(n)
            ys = range(max(0, y - radius), min(width, y + radius + 1))
            xs = range(max(0, x - radius), min(width, x + radius + 1))
            keys = {0}
        else:
            y0, x0 = y // region * region, x // region * region
            ys, xs = range(y0, min(y0 + region, width)), range(x0, min(x0 + region, width))
            keys = set()
            if (y, x) == (y0, x0):
                keys.update(
                    a * width + b
                    for a in range(0, width, region)
                    for b in range(0, width, region)
                    if a * width + b < n
                )
        keys.update(a * width + b for a in ys for b in xs if a * width + b < n)
        return sorted(keys)

    return BlockCSR.from_rows((row(i) for i in range(n)), nq=length, nk=length, bq=block, bk=block)


def workload(name, size, block=32, seed=17, **params):
    if name in {"longformer", "bigbird"}:
        return language(name, size, block, seed=seed, **params)
    return vision(name, size, block, **params)
