"""Block-CSR storage. Indices are zero-based and True means attend."""

from dataclasses import asdict, dataclass
from math import ceil
from operator import index
from pathlib import Path
import json

import torch


@dataclass(frozen=True)
class BlockCSR:
    nq: int
    nk: int
    bq: int
    bk: int
    row_ptr: tuple[int, ...]
    col_idx: tuple[int, ...]

    def __post_init__(self):
        for key in ("nq", "nk", "bq", "bk"):
            value = index(getattr(self, key))
            if value < 1:
                raise ValueError(f"{key} must be positive")
            object.__setattr__(self, key, value)
        for key in ("row_ptr", "col_idx"):
            object.__setattr__(self, key, tuple(map(index, getattr(self, key))))
        ptr = self.row_ptr
        if len(ptr) != self.nrows + 1 or ptr[0] or ptr[-1] != len(self.col_idx):
            raise ValueError("row_ptr must span all block rows and end at nnz")
        if any(left > right for left, right in zip(ptr, ptr[1:])):
            raise ValueError("row_ptr must be monotone")
        if any(k < 0 or k >= self.ncols for k in self.col_idx):
            raise ValueError("K/V block index out of range")
        for r in range(self.nrows):
            row = self.keys(r)
            if len(row) != len(set(row)):
                raise ValueError(f"duplicate block in row {r}")

    @property
    def nrows(self):
        return ceil(self.nq / self.bq)

    @property
    def ncols(self):
        return ceil(self.nk / self.bk)

    def keys(self, r):
        return self.col_idx[self.row_ptr[r] : self.row_ptr[r + 1]]

    @classmethod
    def from_rows(cls, rows, *, nq, nk, bq, bk):
        ptr, cols = [0], []
        for row in rows:
            cols.extend(row)
            ptr.append(len(cols))
        return cls(nq, nk, bq, bk, tuple(ptr), tuple(cols))

    @classmethod
    def from_mask(cls, mask, *, bq, bk, nq=None, nk=None):
        mask = torch.as_tensor(mask, device="cpu")
        if mask.ndim != 2 or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("expected a binary 2-D block mask")
        nq = mask.shape[0] * bq if nq is None else nq
        nk = mask.shape[1] * bk if nk is None else nk
        if (ceil(nq / bq), ceil(nk / bk)) != tuple(mask.shape):
            raise ValueError("mask dimensions disagree with token counts")
        return cls.from_rows(
            (line.nonzero().flatten().tolist() for line in mask),
            nq=nq,
            nk=nk,
            bq=bq,
            bk=bk,
        )

    def block_mask(self, device="cpu"):
        mask = torch.zeros((self.nrows, self.ncols), dtype=torch.bool)
        for r in range(self.nrows):
            if self.keys(r):
                mask[r, list(self.keys(r))] = True
        return mask.to(device)

    def token_mask(self, device="cpu", max_elements=16_777_216):
        """Dense oracle only. Never called by the sparse planner or runtime."""
        if self.nrows * self.bq * self.ncols * self.bk > max_elements:
            raise ValueError("dense mask exceeds safety limit")
        m = self.block_mask(device).repeat_interleave(self.bq, 0)
        return m.repeat_interleave(self.bk, 1)[: self.nq, : self.nk]

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))
