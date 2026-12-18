# Results reported in the paper

These CSVs transcribe the values reported in the HiPC paper. They contain rounded numbers. They are **not raw logs or measurements from this code**. The scheduler never reads this directory.

| File | Location in manuscript | Quantity |
| --- | --- | --- |
| [latency.csv](latency.csv) | Fig. 3 | End-to-end forward latency, ms |
| [profiling_summary.csv](profiling_summary.csv) | Table I | Aggregate timing for four task templates |
| [amortization.csv](amortization.csv) | Table II | Per-layout overhead and break-even count for four selected inputs |
| [ablation.csv](ablation.csv) | Table III | Latency with individual scheduling or execution changes |
| [accuracy.csv](accuracy.csv) | Table IV | Task accuracy in percent |
| [decode.csv](decode.csv) | Fig. 6 | Total latency per 12-step prompt, averaged across prompts |

Compute speedup as baseline time divided by method time. Compute the break-even count as the ceiling of planning cost divided by positive per-inference savings. Rounded values can shift the last digit of a reported ratio.

Table I averages are insufficient to reconstruct a shape-specific profiling table. Table II covers four selected inputs and does not establish an upper bound for all sizes. No additional per-size overhead values or points digitized from scaling curves are supplied here. Put new measurements under a separate run directory.
