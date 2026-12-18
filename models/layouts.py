"""Build block indices and retain the exact token mask inside partial tiles."""

import base64
import json
import zlib
from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from random import Random

import torch

from hipc_attention import BlockCSR


@dataclass
class Pattern:
    csr: BlockCSR
    valid: torch.Tensor | None = None

    def __post_init__(self):
        a = self.csr
        if self.valid is not None:
            expected = (len(a.col_idx), a.bq, a.bk)
            if self.valid.dtype != torch.bool or tuple(self.valid.shape) != expected:
                raise ValueError(f"expected boolean tile masks of shape {expected}")

    def dense(self, device="cpu", limit=32_000_000):
        """Used only by the masked SDPA control and small tests."""
        a = self.csr
        if a.nrows * a.bq * a.ncols * a.bk > limit:
            raise ValueError("SDPA reference exceeds the dense mask limit")
        if self.valid is None:
            return a.token_mask(device, max_elements=limit)
        m = torch.zeros((a.nrows, a.ncols, a.bq, a.bk), dtype=torch.bool)
        for r in range(a.nrows):
            m[r, list(a.keys(r))] = self.valid[a.row_ptr[r] : a.row_ptr[r + 1]]
        return m.transpose(1, 2).reshape(a.nrows * a.bq, -1)[: a.nq, : a.nk].to(device)

    def serial(self):
        record = {"csr": asdict(self.csr), "valid_u8_zlib_base64": None}
        if self.valid is not None:
            raw = self.valid.cpu().contiguous().numpy().tobytes()
            record["valid_u8_zlib_base64"] = base64.b64encode(zlib.compress(raw, 9)).decode()
        return record

    @classmethod
    def parse(cls, record):
        a = BlockCSR(**record["csr"])
        data = record["valid_u8_zlib_base64"]
        if data is None:
            return cls(a)
        size = len(a.col_idx) * a.bq * a.bk
        if size > 512 * 1024 * 1024:
            raise ValueError("layout too large for this reader")
        decoder = zlib.decompressobj()
        raw = decoder.decompress(base64.b64decode(data, validate=True), size + 1)
        if len(raw) != size or not decoder.eof or decoder.unused_data:
            raise ValueError("invalid packed token mask")
        valid = torch.frombuffer(bytearray(raw), dtype=torch.uint8).bool().view(-1, a.bq, a.bk)
        return cls(a, valid)


def save_patterns(path, name, patterns):
    payload = {
        "format": "hipc-token-tiles-v1",
        "model": name,
        "sites": {k: p.serial() for k, p in patterns.items()},
    }
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")


def read_patterns(path, name):
    payload = json.loads(Path(path).read_text())
    if payload["format"] != "hipc-token-tiles-v1" or payload["model"] != name:
        raise ValueError("wrong mask format or model family")
    return {k: Pattern.parse(p) for k, p in payload["sites"].items()}


def _fine(nq, nk, block, rule):
    """Evaluate one query tile at a time. Never allocate a full token matrix."""
    if min(nq, nk, block) < 1:
        raise ValueError("nonpositive layout size")
    cols = ceil(nk / block)
    k = torch.arange(cols * block)[None, :]
    rows, masks = [], []
    for start in range(0, nq, block):
        q = torch.arange(start, start + block)[:, None]
        keep = rule(q, k) & (q < nq) & (k < nk)
        tiles = keep.reshape(block, cols, block).transpose(0, 1)
        ids = tiles.any(dim=(1, 2)).nonzero().flatten()
        rows.append(ids.tolist())
        masks.append(tiles[ids])
    csr = BlockCSR.from_rows(rows, nq=nq, nk=nk, bq=block, bk=block)
    return Pattern(csr, torch.cat(masks).contiguous())


def full(nq, nk, block):
    return Pattern(
        BlockCSR.from_rows(
            (range(ceil(nk / block)) for _ in range(ceil(nq / block))),
            nq=nq,
            nk=nk,
            bq=block,
            bk=block,
        )
    )


def longformer(n, block, radius, globals_=1):
    """Non-global queries use sliding windows and all prefix keys."""
    if not 0 <= globals_ < n or radius < 0:
        raise ValueError("invalid global prefix or window")
    return _fine(
        n - globals_, n, block, lambda q, k: (k < globals_) | ((q + globals_ - k).abs() <= radius)
    )


def bigbird(n, block, random_blocks=3, seed=17):
    """Static, shared-head BigBird variant. First and last blocks are global."""
    if random_blocks < 0:
        raise ValueError("negative random block count")
    count = ceil(n / block)
    rng = Random(seed)
    rows = []
    for i in range(count):
        if i in (0, count - 1):
            rows.append(range(count))
            continue
        keys = {0, count - 1, i - 1, i, i + 1}
        target = min(count, len(keys) + random_blocks)
        while len(keys) < target:
            keys.add(rng.randrange(1, count - 1))
        rows.append(sorted(keys))
    return Pattern(BlockCSR.from_rows(rows, nq=n, nk=n, bq=block, bk=block))


def vision_window(h, w, block, radius):
    """The first token is global. Patch coordinates use a 2-D Chebyshev window."""
    if min(h, w) < 1 or radius < 0:
        raise ValueError("invalid patch grid")

    def rule(q, k):
        dy = ((q - 1) // w - (k - 1) // w).abs()
        dx = ((q - 1) % w - (k - 1) % w).abs()
        return (q == 0) | (k == 0) | ((dy <= radius) & (dx <= radius))

    return _fine(1 + h * w, 1 + h * w, block, rule)


def regional_local(h, w, block, region):
    """Regional tokens precede local tokens. Border regions contain only real patches."""
    if min(h, w, region) < 1:
        raise ValueError("invalid region grid")
    cols = ceil(w / region)
    nr = ceil(h / region) * cols

    def group(x):
        p = x - nr
        return torch.where(x < nr, x, ((p // w) // region) * cols + (p % w) // region)

    return _fine(nr + h * w, nr + h * w, block, lambda q, k: group(q) == group(k))
