"""Prepare one static layout and reuse its schedule for new inputs."""

import torch
from hipc_attention import Config, prepare, profile, schedule
from hipc_attention.patterns import language

layout = language("bigbird", length=3072, block=32)
cfg = Config(slots=16, light_degree=4)
with torch.inference_mode():
    q, k, v = [
        torch.randn(1, 8, layout.nq, 64, device="cuda", dtype=torch.float16) for _ in range(3)
    ]
    table = profile(
        layout,
        q,
        k,
        v,
        config=cfg,
        backend="triton",
        cache="profiles/triton-32-64.json",
        sweep=range(1, 17),
    )
    plan = schedule(layout, table, cfg)
    forward = prepare(plan, q, k, v, backend="triton")
    print(plan.summary())
    for _ in range(3):
        out = forward(torch.randn_like(q), k, v)
        print(out.shape)
    plan.save("runs/gpu-plan.json")
