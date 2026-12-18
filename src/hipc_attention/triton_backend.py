"""Forward-only Triton backend. One program handles one task for one batch/head.

All partial states have shape [BQ, DV+2] with lanes [m, l, u...].
Reduction runs on the same CUDA stream after the producing kernels.
"""

from collections import defaultdict
from math import sqrt

import torch
import triton
import triton.language as tl


@triton.jit
def _segments(
    Q,
    K,
    V,
    Col,
    Meta,
    Out,
    State,
    scale,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    F: tl.constexpr,
    SLOTS: tl.constexpr,
    WRITE_STATE: tl.constexpr,
):
    task = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    rows = tl.arange(0, BQ)
    keys = tl.arange(0, BK)
    d = tl.arange(0, D)
    dv = tl.arange(0, DV)
    for j in tl.static_range(F):
        meta = Meta + (task * F + j) * 4
        row = tl.load(meta)
        start = tl.load(meta + 1)
        stop = tl.load(meta + 2)
        slot = tl.load(meta + 3)
        qi = row * BQ + rows
        qo = (bh * NQ + qi)[:, None]
        q = tl.load(Q + qo * D + d[None, :], mask=qi[:, None] < NQ, other=0.0)
        m = tl.full([BQ], -float("inf"), tl.float32)
        l = tl.zeros([BQ], tl.float32)
        u = tl.zeros([BQ, DV], tl.float32)
        for i in range(start, stop):
            ki = tl.load(Col + i) * BK + keys
            ko = (bh * NK + ki)[:, None]
            k = tl.load(K + ko * D + d[None, :], mask=ki[:, None] < NK, other=0.0)
            v = tl.load(V + ko * DV + dv[None, :], mask=ki[:, None] < NK, other=0.0)
            scores = tl.dot(q, tl.trans(k)) * scale
            scores = tl.where(ki[None, :] < NK, scores, -float("inf"))
            new_m = tl.maximum(m, tl.max(scores, axis=1))
            alpha = tl.exp(m - new_m)
            p = tl.exp(scores - new_m[:, None])
            l = l * alpha + tl.sum(p, axis=1)
            u = u * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m = new_m
        if WRITE_STATE:
            dest = State + ((bh * SLOTS + slot) * BQ + rows) * (DV + 2)
            tl.store(dest, m)
            tl.store(dest + 1, l)
            tl.store(dest[:, None] + 2 + dv[None, :], u)
        else:
            tl.store(Out + qo * DV + dv[None, :], u / l[:, None], mask=qi[:, None] < NQ)


@triton.jit
def _reduce(
    State, Groups, Out, NQ: tl.constexpr, DV: tl.constexpr, BQ: tl.constexpr, SLOTS: tl.constexpr
):
    g = Groups + tl.program_id(0) * 3
    bh = tl.program_id(1).to(tl.int64)
    row = tl.load(g)
    first = tl.load(g + 1)
    count = tl.load(g + 2)
    r = tl.arange(0, BQ)
    dv = tl.arange(0, DV)
    m = tl.full([BQ], -float("inf"), tl.float32)
    l = tl.zeros([BQ], tl.float32)
    u = tl.zeros([BQ, DV], tl.float32)
    for i in range(0, count):
        base = State + ((bh * SLOTS + first + i) * BQ + r) * (DV + 2)
        mi = tl.load(base)
        li = tl.load(base + 1)
        ui = tl.load(base[:, None] + 2 + dv[None, :])
        new_m = tl.maximum(m, mi)
        a = tl.exp(m - new_m)
        b = tl.exp(mi - new_m)
        l = a * l + b * li
        u = a[:, None] * u + b[:, None] * ui
        m = new_m
    qi = row * BQ + r
    offsets = (bh * NQ + qi)[:, None] * DV + dv[None, :]
    tl.store(Out + offsets, u / l[:, None], mask=qi[:, None] < NQ)


class Prepared:
    """Immutable device metadata. Each invocation owns its output and workspace."""

    def __init__(self, plan, q, k, v, scale=None, separate=False):
        layout = plan.layout
        if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Triton needs CUDA with fp16 or bf16 inputs")
        if torch.cuda.get_device_capability(q.device)[0] < 8:
            raise ValueError("target an Ampere or newer GPU")
        if any(x not in (16, 32, 64, 128) for x in (layout.bq, layout.bk, q.size(-1), v.size(-1))):
            raise ValueError("BQ, BK, D and DV must each be 16, 32, 64 or 128")
        self.layout = layout
        self.device, self.dtype = q.device, q.dtype
        self.shapes = (q.shape, k.shape, v.shape)
        self.bh = q.size(0) * q.size(1)
        if self.bh > 65535:
            raise ValueError("batch x heads exceeds the grid.y limit")
        self.scale = float(scale) if scale is not None else 1 / sqrt(q.size(-1))
        self.cols = torch.tensor(layout.col_idx, device=q.device, dtype=torch.int32)
        groups = [(g.row, g.first_slot, g.count) for g in plan.reductions]
        self.slots = plan.state_count
        self.launches = []
        for wave in plan.waves:
            batches = defaultdict(list)
            for task in wave:
                rows = []
                for c in task.chunks:
                    base = layout.row_ptr[c.row]
                    slot = c.slot
                    if separate and slot < 0:
                        slot = self.slots
                        self.slots += 1
                        groups.append((c.row, slot, 1))
                    rows.append((c.row, base + c.start, base + c.end, slot))
                batches[(task.op, len(rows))].append(rows)
            for (op, width), rows in batches.items():
                meta = torch.tensor(rows, device=q.device, dtype=torch.int32)
                self.launches.append((op, width, separate or op == "partial", meta))
        self.groups = torch.tensor(groups, device=q.device, dtype=torch.int32)

    def buffers(self):
        q, _, v = self.shapes
        out = torch.zeros((*q[:3], v[-1]), device=self.device, dtype=self.dtype)
        state = torch.empty(
            (self.bh, max(1, self.slots), self.layout.bq, v[-1] + 2),
            device=self.device,
            dtype=torch.float32,
        )
        return out, state

    def segment_kernel(self, item, q, k, v, out, state):
        _, width, partial, meta = item
        a = self.layout
        return _segments[(len(meta), self.bh)](
            q,
            k,
            v,
            self.cols,
            meta,
            out,
            state,
            self.scale,
            a.nq,
            a.nk,
            q.size(-1),
            v.size(-1),
            a.bq,
            a.bk,
            width,
            self.slots,
            partial,
            num_warps=4,
            num_stages=2,
        )

    def reduction_kernel(self, out, state):
        return _reduce[(len(self.groups), self.bh)](
            state,
            self.groups,
            out,
            self.layout.nq,
            out.size(-1),
            self.layout.bq,
            self.slots,
            num_warps=4,
            num_stages=2,
        )

    def __call__(self, q, k, v):
        inputs = (q, k, v)
        if tuple(x.shape for x in inputs) != self.shapes or any(
            x.dtype != self.dtype or x.device != self.device or not x.is_contiguous()
            for x in inputs
        ):
            raise ValueError(
                "expected contiguous Q/K/V matching the prepared shape, dtype and device"
            )
        if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
            raise RuntimeError("forward only, use torch.inference_mode() or the torch backend")
        with torch.cuda.device(self.device):
            out, state = self.buffers()
            for item in self.launches:
                self.segment_kernel(item, q, k, v, out, state)
            if len(self.groups):
                self.reduction_kernel(out, state)
        return out
