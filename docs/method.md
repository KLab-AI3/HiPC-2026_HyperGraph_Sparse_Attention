# From a sparse mask to a GPU schedule

[Project home](../README.md) · [Experiments](experiments.md) · [Paper results](results.md)

## Why assign work at the block-row level?

<p align="center">
  <a href="assets/fig1-challenges.png"><img src="assets/fig1-challenges.png" width="720" alt="Figure 1. Short rows, long rows, split-row reduction and key/value reuse across rows."></a>
</p>

*Figure 1 from the paper. Row length controls the amount of work. The identities of the interacting K/V blocks determine which tasks can reuse data.*

When one CTA handles every row independently, the longest rows can determine the end of a wave. Very short rows can leave much of a CTA idle. Splitting a row changes where its softmax is computed. Placing two rows far apart can also waste opportunities to reuse the same K/V data.

| Paper | Source | Computation |
| --- | --- | --- |
| V-B, Eq. 4 | [layout.py](../src/hipc_attention/layout.py) | Block-CSR construction and row slices |
| V-C | [profiling.py](../src/hipc_attention/profiling.py), [costs.py](../src/hipc_attention/costs.py) | Shape measurements, feasibility and reuse |
| V-D, Algorithm 1 | [planner.py](../src/hipc_attention/planner.py) | Crossover, split costs and balanced intervals |
| V-E/F, Algorithm 2 | [hypergraph.py](../src/hipc_attention/hypergraph.py) | Weighted nets, matching, placement and refinement |
| V-G, Algorithm 3 | [planner.py](../src/hipc_attention/planner.py) | Disjoint light-row bins within each wave |
| V-H | [runtime.py](../src/hipc_attention/runtime.py) | Online state updates and stable merging |
| V-I/J, Eqs. 7–11 | [triton_backend.py](../src/hipc_attention/triton_backend.py) | Device metadata, wave dispatch and segmented reduction |

## Layout and task formation

Let `r` be a query block row. Its list is `col_idx[row_ptr[r]:row_ptr[r+1]]`. A chunk `(r,s,e)` covers positions `[s,e)` **inside that list**. For a row with keys `[0,3,6,9,11,14]`, chunk `(r,2,4)` visits keys 6 and 9. It never visits keys 2 and 3 merely because they match the bounds.

For a candidate split into $p$ balanced intervals, Equation 5 uses

$$
T_r(p)=\max_g L_{\mathrm{part}}(r,I_g)+\mathrm{RedCost}(r,p).
$$

The crossover is the first **profiled block count** whose best feasible split strictly beats single-segment execution. The code uses the inclusive degree form of the threshold. An eligible row is checked again because a higher degree does not guarantee a win. Ties against single execution leave the row intact. Equal winning splits favor fewer partial states.

By default the scheduler considers 2, 4 and 8 segments where they fit. The six-row example also considers 3 and 6 to illustrate the alternatives in Figure 2. Its cost policy is intentionally dimensionless. Neither the example nor its plan is a trace from the paper.

## Hypergraph placement

Every logical chunk contributes one weighted vertex. A row net connects chunks of the same row. Each K/V net connects all chunks reading a particular block. A net touching three waves pays two cut penalties even if many of its vertices share one of those waves.

$$
J(\Pi)=\sum_{w}\max_{v\in P_w}w(v)+\sum_{e}(\lambda_\Pi(e)-1)\omega_e.
$$

The implementation contracts disjoint pairs with high shared-net ratings, places the resulting groups in decreasing order of critical-path latency, and refines the assignment at vertex granularity. The cost of adding a group is the increase in the wave maximum plus charges for nets already present elsewhere but absent in the destination. The algorithm also considers opening a wave. Refinement accepts strictly positive gains.

For high-degree nets, pair discovery considers the next `neighborhood` pins per vertex in CSR task order. The objective retains every pin. `slots` counts logical tasks before fusion. A wave is a scheduling group. CUDA block residency and concurrent execution across kernel launches are not guaranteed. The pairwise control uses a weighted clique expansion, dividing each net weight by its pin count minus one.

## Fusion and online softmax

Light-row fusion considers complete, unsplit rows in one wave. A candidate with positive savings is ranked by the sum of single latencies minus fused latency, divided by its row count. Selected bins must be disjoint. The default maximum bin size is two. The implementation supports up to four. Each row has an independent accumulator.

For two partial states, use a common maximum to prevent overflow.

$$
\begin{aligned}
m &= \max(m_A,m_B),\\
\ell &= e^{m_A-m}\ell_A+e^{m_B-m}\ell_B,\\
u &= e^{m_A-m}u_A+e^{m_B-m}u_B,\\
O &= u/\ell.
\end{aligned}
$$

Normalizing each chunk first and averaging its output generally gives the wrong result. The PyTorch path uses pairwise reduction. Triton writes FP32 partial states to a contiguous workspace and runs a final segmented reduction. This is the global-memory fallback described in Section V-H. Empty block rows yield zero by convention.

## Profiling and dispatch

`profile` measures representative tasks and saves entries under shape keys such as `single:6`, `partial:3`, `fused:1,2` and `reduce:2`. A key has meaning only inside its device, software, dtype, backend, channel and tile signature. Use `sweep=range(1, 65)` for an explicit degree sweep. The default uses observed degrees plus one- and two-block calibration probes. A change in the mask can reuse matching keys.

The template records store latency in ms, shared memory in bytes, registers per thread, warps, occupancy in [0,1] and a feasibility flag. Resource fields are nullable. The Triton wrapper reads available compiler metadata. Hardware counters such as achieved occupancy require external profiling. A requested limit rejects missing data. A required single task with no feasible entry raises an error. Missing optional candidates are skipped.

The measured difference between two-block and one-block single latency, clamped at zero, approximates a K/V reload penalty. Supply a calibrated value through `reload_ms` or `--reload-ms`. The proxy includes compute time. Fused profiling uses overlapping prefixes. Split cost includes the reduction kernel but has no independent dispatch calibration. These are implementation choices where the paper does not provide device-specific values.

The exported plan contains wave-ordered tasks, row-relative intervals and the reduction map. A partial chunk writes to its unique slot. Each reduction record reads a contiguous slot interval for one query row. Device metadata is prepared once. Invocations allocate independent output and workspace tensors. One Triton program executes one single, partial or fused task per batch and head. Fused programs process rows in a static loop. The backend groups compatible launches within each wave and then issues the reduction kernel on the same stream.

Cache files are local to a profiling environment. Use a new cache after changing the device, driver, kernel code, timing protocol or CPU model. Do not use a device profile from another machine without recalibration.
