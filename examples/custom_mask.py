"""Non-square blocks, incomplete edge tiles, and an empty row."""

import torch
from hipc_attention import BlockCSR, DemoCosts, schedule, execute

mask = [[1, 0, 0, 1], [0, 0, 0, 0], [1, 1, 1, 0]]
layout = BlockCSR.from_mask(mask, bq=16, bk=32, nq=41, nk=109)
plan = schedule(layout, DemoCosts())
q = torch.randn(1, 1, 41, 32)
k = torch.randn(1, 1, 109, 32)
v = torch.randn(1, 1, 109, 64)
print(execute(plan, q, k, v).shape)
layout.save("layout.json")
