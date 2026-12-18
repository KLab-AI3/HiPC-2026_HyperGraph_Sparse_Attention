# Achieving Efficient Block-Sparse Attention on GPUs with Hypergraph-Guided Scheduling

 
[Changxin Li](mailto:cxl1492@case.edu) and [Sanmukh Kuppannagari](mailto:sanmukh.kuppannagari@case.edu)  
Case Western Reserve University · HiPC 2026

[Method](docs/method.md) · [GPU execution](#run-on-a-gpu) · [Experiments](docs/experiments.md) · [Reported results](#results-reported-in-the-paper) · [Citation](#citation)

A sparse attention mask specifies which query and key blocks interact. It leaves open how much work each GPU thread block should perform, which tasks should run close together, and how to combine partial outputs. This project uses a weighted hypergraph to make those decisions while preserving the input mask and the softmax normalization of every query.

> **Implementation status**  
> This repository contains a single-device reference implementation reconstructed from the paper. It includes a PyTorch executor and a forward-only Triton backend. The original experimental kernels, device profiles, trained checkpoints and raw timing logs are unavailable in this release. The reported paper results below are separate from measurements made with this code.

## How the schedule works

[![Figure 2. From the sparse mask through task formation and hypergraph wave scheduling to kernel dispatch.](docs/assets/fig2-workflow.png)](docs/assets/fig2-workflow.png)

*Figure 2 from the paper. Select the image to inspect the full workflow.*

1. **Represent the mask.** Block-CSR stores the key blocks attended by each query block row.
2. **Form tasks.** A long row is split only when the predicted critical path plus reduction cost beats a single task.
3. **Schedule related tasks.** Row nets connect partial states that must be merged. K/V nets connect tasks that read the same blocks. The scheduler trades off wave latency and the cost of splitting these nets.
4. **Execute the plan.** Eligible light rows share a CTA while keeping separate softmax states. A segmented reduction combines the states of split rows.

The [method guide](docs/method.md) maps Algorithms 1–3 and Equations 4–11 to the source files.

## Repository structure

To follow a mask through the scheduler, start with [task formation](src/hipc_attention/planner.py), then see [hypergraph scheduling](src/hipc_attention/hypergraph.py) and [GPU execution](src/hipc_attention/triton_backend.py).

| Directory | Contents |
| --- | --- |
| [`src/hipc_attention/`](src/hipc_attention/) | Block-CSR layouts, task profiling, hypergraph scheduling and execution with PyTorch or Triton |
| [`models/`](models/) | Longformer, BigBird, Vision Longformer and RegionViT reference implementations with shared attention dispatch |
| [`adapters/`](adapters/) | Model-specific interfaces for loading checkpoints, preparing inputs and running inference |
| [`masks/`](masks/) | Three mask presets per model and a [layout generator](masks/export.py) |
| [`datasets/`](datasets/) | Loaders and input formats for [WikiHop](datasets/wikihop/) and [ImageNet](datasets/imagenet/). Supply the evaluation data locally. |
| [`configs/`](configs/) | Operator benchmark settings and [model configurations](configs/models/) |
| [`benchmarks/`](benchmarks/) | [Operator benchmarks](benchmarks/operator.py), [end-to-end evaluation](benchmarks/model_eval.py), baselines and plotting scripts |
| [`examples/`](examples/) | GPU examples for preset layouts and custom block masks |
| [`tests/`](tests/) | Correctness tests for scheduling, attention outputs and model integration |
| [`results/paper/`](results/paper/) | CSV tables transcribed from the paper |
| [`docs/`](docs/) | Method and experiment guides, model instructions and figures from the paper |
| [`.github/`](.github/) | Automated test workflow and templates for issues and pull requests |

## Run on a GPU

Use Python 3.10 or newer on Linux with an NVIDIA Ampere or newer GPU. Install the CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) and its compatible Triton package. The paper reports experiments on one NVIDIA A100 80 GB with PyTorch 2.1 and CUDA 12.1.

```bash
git clone https://github.com/KLab-AI3/HiPC-2026_HyperGraph_Sparse_Attention.git
cd HiPC-2026_HyperGraph_Sparse_Attention
python -m pip install -e ".[dev,plots]"
python examples/gpu.py
```

The [GPU example](examples/gpu.py) profiles task shapes, schedules a fixed mask, and reuses the resulting metadata for new inputs. The first run includes offline profiling. Repeated calls can reuse the saved table.

### Schedule a custom block mask

The mask below has three query block rows and six K/V blocks. A 1 selects all valid tokens in the corresponding block. The second row interacts with all six blocks and is considered for splitting if its profiled cost warrants it.

Inputs are contiguous fp16 or bf16 tensors in batch, head, token and channel order. The two block sizes and the query/key and value widths can each be 16, 32, 64 or 128. The same block mask applies to all batch items and heads.

For larger layouts, use [BlockCSR](src/hipc_attention/layout.py) with existing row pointers and column indices, or pass lists of interacting K/V blocks to `BlockCSR.from_rows`. See [profiling and dispatch](docs/method.md#profiling-and-dispatch) for cache keys and resource fields.

## Experiments

| Goal | Entry point |
| --- | --- |
| Profile and execute on one GPU | [examples/gpu.py](examples/gpu.py) |
| Compare operator variants | [benchmarks/operator.py](benchmarks/operator.py) |
| Run a model with local checkpoints and data | [benchmarks/model_eval.py](benchmarks/model_eval.py) |
| Plot paper data or a new run | [benchmarks/plot.py](benchmarks/plot.py) |

```bash
python -m benchmarks.operator --config configs/fixed.json --device cuda --backend triton \
    --methods full no-split pairwise no-row-fusion rowwise --out runs/fixed
```

The included pattern generators approximate four mask families for **operator-level** experiments. The [experiment guide](docs/experiments.md) explains baseline compatibility, how to supply a real mask, and which artifacts are needed for end-to-end reproduction.

## Results reported in the paper

The paper evaluates a single NVIDIA A100 80 GB GPU. Across the twelve fixed-size inputs, it reports **1.35× to 3.64×** end-to-end speedup over Block Sparse Attention.

[![Figure 3. End-to-end latency of four attention backends at three sizes for each model.](docs/assets/fig3-latency.png)](docs/assets/fig3-latency.png)

*Figure 3 from the paper. Lower latency is better. The table gives speedup over Block Sparse Attention in the same input order.*

| Workload | Inputs | Reported speedup |
| --- | --- | --- |
| Longformer | 1K, 3K, 5K | 2.69×, 2.22×, 2.30× |
| BigBird | 1K, 3K, 5K | 3.12×, 3.47×, 3.64× |
| Vision Longformer | 128², 224², 384² | 1.35×, 1.44×, 1.52× |
| RegionViT | 128², 224², 384² | 1.80×, 1.98×, 3.01× |

[Scaling, accuracy and decoding](docs/results.md) · [Reported data in CSV format](results/paper/README.md)

## Scope

This implementation is intended for static or reusable block layouts. Active blocks are fully visible except for padding beyond the specified token lengths. It does not implement within-block causal masking, attention dropout, multi-GPU placement or KV caching. A block mask alone cannot represent arbitrary token-level exceptions. Floating-point reduction order can change the last digits of a result.

## Citation

```bibtex
@inproceedings{li2026hypergraph,
  author    = {Changxin Li and Sanmukh Kuppannagari},
  title     = {Achieving Efficient Block-Sparse Attention on {GPUs} with Hypergraph-Guided Scheduling},
  booktitle = {IEEE International Conference on High Performance Computing, Data, and Analytics (HiPC)},
  year      = {2026},
  url       = {https://github.com/KLab-AI3/HiPC-2026_HyperGraph_Sparse_Attention}
}
```

[BibTeX](citation.bib) · [CITATION.cff](CITATION.cff) · [Contributing](CONTRIBUTING.md) · [Licensing status](LICENSE)

## Acknowledgments

The work reported in the paper was supported by the U.S. National Science Foundation under awards 2411447 and 2425535 and used the High Performance Computing Resource in the Core Facility for Advanced Research Computing at Case Western Reserve University.
