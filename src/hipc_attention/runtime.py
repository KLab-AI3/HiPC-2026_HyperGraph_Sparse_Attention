"""Streaming PyTorch reference, dense oracle and a reusable dispatch wrapper."""

from math import sqrt

import torch


def check_inputs(layout, q, k, v):
    if any(t.ndim != 4 or not t.is_floating_point() for t in (q, k, v)):
        raise ValueError("floating [batch, heads, tokens, channels] tensors required")
    if any(
        t.device != q.device or t.dtype != q.dtype or t.shape[:2] != q.shape[:2] for t in (k, v)
    ):
        raise ValueError("devices, dtypes, batch and head counts must match")
    if q.shape[-2] != layout.nq or k.shape[-2] != layout.nk or v.shape[-2] != layout.nk:
        raise ValueError("token dimensions disagree with the layout")
    if q.shape[-1] != k.shape[-1] or min(*q.shape, v.shape[-1]) <= 0:
        raise ValueError("invalid channel dimensions or empty batch")


def merge(left, right):
    """Section V-H. Keep unnormalized states until the last merge."""
    if left is None:
        return right
    ma, la, ua = left
    mb, lb, ub = right
    m = torch.maximum(ma, mb)
    a, b = (ma - m).exp(), (mb - m).exp()
    return m, a * la + b * lb, a * ua + b * ub


def _chunk(layout, c, q, k, v, scale):
    qr = q[:, :, c.row * layout.bq : (c.row + 1) * layout.bq]
    state = None
    base = layout.row_ptr[c.row]
    for col in layout.col_idx[base + c.start : base + c.end]:
        part = slice(col * layout.bk, (col + 1) * layout.bk)
        scores = (qr @ k[:, :, part].transpose(-1, -2)) * scale
        m = scores.amax(-1, keepdim=True)
        p = (scores - m).exp()
        state = merge(state, (m, p.sum(-1, keepdim=True), p @ v[:, :, part]))
    return state


def _finish(state):
    return state[2] / state[1]


def execute(plan, q, k, v, *, scale=None, separate=False):
    """Torch executor. With separate=True defer all output normalization."""
    layout = plan.layout
    check_inputs(layout, q, k, v)
    dtype = q.dtype
    accum = torch.float64 if dtype == torch.float64 else torch.float32
    q, k, v = (t.to(accum) for t in (q, k, v))
    scale = 1 / sqrt(q.size(-1)) if scale is None else float(scale)
    outputs, states, deferred = {}, [None] * plan.state_count, {}
    for wave in plan.waves:
        for task in wave:
            for c in task.chunks:
                s = _chunk(layout, c, q, k, v, scale)
                if c.slot >= 0:
                    states[c.slot] = s
                elif separate:
                    deferred[c.row] = s
                else:
                    outputs[c.row] = _finish(s)
    for g in plan.reductions:
        parts = states[g.first_slot : g.first_slot + g.count]
        while len(parts) > 1:
            parts = [
                merge(parts[i], parts[i + 1]) if i + 1 < len(parts) else parts[i]
                for i in range(0, len(parts), 2)
            ]
        if separate:
            deferred[g.row] = parts[0]
        else:
            outputs[g.row] = _finish(parts[0])
    outputs.update({r: _finish(s) for r, s in deferred.items()})
    for r in range(layout.nrows):
        if not layout.keys(r):
            n = min(layout.bq, layout.nq - r * layout.bq)
            outputs[r] = v.new_zeros((*q.shape[:2], n, v.size(-1)))
    return torch.cat([outputs[r] for r in range(layout.nrows)], dim=2).to(dtype)


def dense_reference(layout, q, k, v, *, scale=None, max_elements=16_777_216):
    """Explicit masked softmax for small correctness checks."""
    check_inputs(layout, q, k, v)
    if q.shape[0] * q.shape[1] * layout.nq * layout.nk > max_elements:
        raise ValueError("dense reference exceeds size limit")
    mask = layout.token_mask(q.device, max_elements)
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    scale = 1 / sqrt(q.size(-1)) if scale is None else float(scale)
    scores = (q.to(dtype) @ k.to(dtype).transpose(-1, -2)) * scale
    scores = scores.masked_fill(~mask, -torch.inf)
    scores = torch.where(mask.any(-1, keepdim=True), scores, 0.0)
    probs = scores.softmax(-1).masked_fill(~mask, 0)
    return (probs @ v.to(dtype)).to(q.dtype)


def prepare(plan, q, k, v, backend="torch", *, scale=None, separate=False):
    """Build device metadata once. The callable accepts new values of the same shape."""
    check_inputs(plan.layout, q, k, v)
    sig = plan.signature
    if sig:
        from .profiling import signature

        if sig != signature(plan.layout, q, v, backend):
            raise ValueError("profile signature differs from the requested runtime")
    if backend == "torch":
        return lambda a, b, c: execute(plan, a, b, c, scale=scale, separate=separate)
    if backend != "triton":
        raise ValueError("choose torch or triton")
    from .triton_backend import Prepared

    return Prepared(plan, q, k, v, scale, separate)
