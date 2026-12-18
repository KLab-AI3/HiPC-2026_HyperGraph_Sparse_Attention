# Results reported in the HiPC paper

[Project home](../README.md) · [Data tables](../results/paper/README.md) · [Experiment guide](experiments.md)

The figures and values on this page come from the manuscript by Changxin Li and Sanmukh Kuppannagari. The study uses one NVIDIA A100 80 GB. No values on this page were measured with the reference implementation in this repository.

## Scaling

[![Figure 4. Longformer and BigBird sequence length scaling, followed by Vision Longformer and RegionViT image resolution scaling.](assets/fig4-scaling.png)](assets/fig4-scaling.png)

*Figure 4. The first two panels vary sequence length. The last two vary image resolution. Click the plot to view all input sizes.*

| Workload | Largest input | vs. SDPA | vs. xFormers | vs. BSA |
| --- | ---: | ---: | ---: | ---: |
| Longformer | 131,072 tokens | 5.20× | 4.56× | 2.42× |
| BigBird | 131,072 tokens | 4.55× | 3.65× | 1.82× |
| Vision Longformer | 8192 × 8192 | 4.43× | 3.81× | 1.62× |
| RegionViT | 8192 × 8192 | 5.67× | 4.60× | 2.81× |

These ratios describe the largest input in each panel. The fixed-size evaluation in [Figure 3](../README.md#results-reported-in-the-paper) uses different inputs.

## Profiling and planning

[Table I](../results/paper/profiling_summary.csv) reports 2,496 task shapes and 10.36 seconds to build the hardware table. This cost is shared across compatible layouts. Each layout has a separate schedule construction cost.

| Selected layout | Planning time | Savings per inference | Inferences to amortize |
| --- | ---: | ---: | ---: |
| Longformer, 1K | 1.32 ms | 0.701 ms | 2 |
| BigBird, 1K | 1.63 ms | 0.553 ms | 3 |
| Vision Longformer, 224 × 224 | 0.67 ms | 0.109 ms | 7 |
| RegionViT, 224 × 224 | 0.70 ms | 0.148 ms | 5 |

The break-even counts in [Table II](../results/paper/amortization.csv) cover layout planning only. The [ablation table](../results/paper/ablation.csv) gives the individual effects of decomposition, hypergraph scheduling and fused accumulation.

## Accuracy

| Model | Dataset | Dense | BSA | Hypergraph schedule |
| --- | --- | ---: | ---: | ---: |
| Longformer | WikiHop | 72.3% | 75.0% | 75.0% |
| BigBird | WikiHop | 72.4% | 75.9% | 75.9% |
| Vision Longformer | ImageNet | 83.8% | 83.7% | 83.7% |
| RegionViT | ImageNet | 82.8% | 83.2% | 83.2% |

[Table IV](../results/paper/accuracy.csv) compares the task accuracy of models trained for 10 epochs on WikiHop or 300 epochs on ImageNet. BSA and the proposed method use the same masks. Identical reported accuracy does not imply bitwise equality of floating-point outputs.

## Autoregressive decoding

<p align="center">
  <a href="assets/fig6-decode.png"><img src="assets/fig6-decode.png" width="670" alt="Figure 6. Mean total latency for 12 decoding steps on Longformer and BigBird without KV caching."></a>
</p>

*Figure 6. Each observation is the total time for 12 steps with full-context recomputation. The reported value averages these totals over WikiHop prompts.*

The paper reports 13.3 to 8.9 ms on Longformer and 9.7 to 5.8 ms on BigBird relative to BSA. These correspond to 1.49× and 1.67× speedups. The [decode CSV](../results/paper/decode.csv) includes all four methods.
