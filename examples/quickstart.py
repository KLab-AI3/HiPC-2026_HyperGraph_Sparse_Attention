"""Run with python examples/quickstart.py after an editable install."""

import torch
from hipc_attention import BlockCSR, Config, DemoCosts, dense_reference, execute, schedule

torch.manual_seed(17)
# Six query rows, eight K/V blocks. Rows 0 and 2 share K2 with the heavy row.
layout = BlockCSR.from_rows(
    [[1, 2], [0, 1, 2, 3, 4, 5], [2], [4, 5], [1, 2, 6, 7], [6]],
    nq=96,
    nk=128,
    bq=16,
    bk=16,
)
# Dimensionless example costs exercise the scheduling path without a device profile.
plan = schedule(layout, DemoCosts(), Config(slots=4, splits=(2, 3, 6)))
print(plan.summary())
for w, tasks in enumerate(plan.waves):
    print(f"Wave {w}")
    for task in tasks:
        print(" ", task.op, task.chunks)
print("Reduction groups:", plan.reductions)
q = torch.randn(1, 2, 96, 32)
k = torch.randn(1, 2, 128, 32)
v = torch.randn(1, 2, 128, 16)
out = execute(plan, q, k, v)
torch.testing.assert_close(out, dense_reference(layout, q, k, v), atol=1e-5, rtol=1e-5)
print("Output shape:", tuple(out.shape))
plan.save("runs/example-plan.json")
