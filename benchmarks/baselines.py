"""Adapters for external operators. No automatic fallback to another method."""

import torch
import torch.nn.functional as F


def baseline(name, layout, q, k, v, dense_limit):
    b, h, nq, d = q.shape
    if name in ("sdpa", "xformers"):
        if b * h * layout.nq * layout.nk > dense_limit:
            raise ValueError("dense attention exceeds --dense-limit")
        keep = layout.token_mask(q.device, max_elements=dense_limit)
        if name == "sdpa":
            return lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=keep, dropout_p=0.0)
        from xformers.ops import memory_efficient_attention

        bias = torch.zeros_like(keep, dtype=q.dtype).masked_fill_(~keep, -torch.inf)
        bias = bias[None, None].expand(b, h, -1, -1)
        args = [x.transpose(1, 2) for x in (q, k, v)]
        return lambda: memory_efficient_attention(*args, attn_bias=bias, p=0.0).transpose(1, 2)
    if name == "bsa":
        if not q.is_cuda or layout.bq != 128 or layout.bk != 128 or d not in (32, 64, 128):
            raise ValueError("MIT BSA requires CUDA, 128x128 blocks and D in {32,64,128}")
        if q.dtype not in (torch.float16, torch.bfloat16) or v.size(-1) != d:
            raise ValueError("MIT BSA requires fp16/bf16 and matching value width")
        from block_sparse_attn import block_sparse_attn_func

        def offsets(n):
            return torch.arange(b + 1, device=q.device, dtype=torch.int32) * n

        cq, ck = offsets(nq), offsets(layout.nk)
        types = torch.ones(h, dtype=torch.int32, device=q.device)
        mask = layout.block_mask(q.device)[None, None].expand(b, h, -1, -1).contiguous()

        def call():
            packed = [x.transpose(1, 2).reshape(-1, h, d).contiguous() for x in (q, k, v)]
            result = block_sparse_attn_func(
                *packed, cq, ck, types, None, mask, nq, layout.nk, 0.0, is_causal=False
            )
            return result.reshape(b, nq, h, d).transpose(1, 2)

        return call
    raise ValueError(f"unknown baseline {name}")
