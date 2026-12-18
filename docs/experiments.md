# Experiment guide

[Project home](../README.md) · [Method](method.md) · [Reported results](results.md)

Use the operator benchmark to measure one attention call on new tensors. Use the model harness only when a local adapter provides a real model and evaluation inputs. The [paper tables](../results/paper/README.md) are kept separately from both workflows.

## Environment

The manuscript specifies PyTorch 2.1, CUDA 12.1, a single NVIDIA A100 80 GB, 10 warm-up iterations and 100 synchronized samples. The Python code requires Python 3.10 or later. To target the paper's software family, one possible setup uses Python 3.10 on Linux.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "torch==2.1.2" --index-url https://download.pytorch.org/whl/cu121
python -m pip install "numpy<2" -e ".[dev,plots]"
```

The patch version above is a packaging choice. The paper does not record an exact patch version or all compiler and dependency revisions. Use a Triton version compatible with your PyTorch installation. Keep separate environments for external kernels that require incompatible versions.

## Choose the input

| Preset | Input sizes | Intended use |
| --- | --- | --- |
| [smoke.json](../configs/smoke.json) | Small language and vision inputs | Inspect the workflow cheaply |
| [fixed.json](../configs/fixed.json) | 1K, 3K, 5K tokens or 128, 224, 384 pixels per side | Figure 3 input families and operator ablations |
| [scaling.json](../configs/scaling.json) | Up to 131,072 tokens or 8192 pixels per side | Figure 4 range, one operator at a time |

K means 1,024 in these presets. The presets choose illustrative batch sizes, head counts, block sizes, patch sizes and random seeds. The paper does not provide the exact per-layer masks or all model parameters. In particular, the [vision generators](../src/hipc_attention/patterns.py) map a patch count to a grid of blocks. They do not implement the multistage backbones.

For a measured layout use `--layout path/to/layout.json`. The JSON object has six fields.

```json
{
  "nq": 64, "nk": 128, "bq": 32, "bk": 32,
  "row_ptr": [0, 2, 5],
  "col_idx": [0, 2, 1, 2, 3]
}
```

Only the final block may be shorter than its configured size along each axis. Preserve the original block order. Never promote a partially masked block to a fully visible block when evaluating agreement with an original model.

## Measure operators

From the repository root, build the profile before collecting the repeated execution measurements.

```bash
python -m benchmarks.operator --config configs/fixed.json \
  --backend triton --device cuda --profile-only --out runs/profiling

python -m benchmarks.operator --config configs/fixed.json \
  --backend triton --device cuda --methods full rowwise no-split pairwise \
  no-row-fusion separate-output --out runs/ablations

python -m benchmarks.operator --config configs/scaling.json --model longformer \
  --size 131072 --device cuda --backend triton --methods full rowwise --out runs/long

python -m benchmarks.plot --run runs/ablations/latency.csv --out runs/ablations/latency.png
```

Each output directory contains the config and environment, mask JSON and, for timed runs, summary CSV and sample JSON. Use a fresh `--out` per invocation. The cache defaults to `profiles/`. A cache hit reuses timings. To measure cold profiling cost, supply a fresh `--cache-dir`.

The timer excludes profile construction and metadata preparation. CUDA runs use stream events with synchronization. The operator call includes its forward dispatch, output and state buffers. Host-side planning times include decomposition, placement and fusion. The profile update field is shared across variants of one layout and should be counted only once. The profile construction time includes any compilation and cache I/O during the update.

### Controls

| Method | Change |
| --- | --- |
| `full` | Profile-guided splitting, weighted hypergraph placement and eligible light-row fusion |
| `rowwise` | Original row order, one unsplit task per nonempty row, no fusion |
| `no-split` | Disable heavy-row decomposition |
| `pairwise` | Use a weighted graph in place of multiway nets |
| `no-row-fusion` | Execute eligible full rows separately |
| `separate-output` | Defer finalization. Triton materializes states for full rows and uses a separate reduction pass |

The last two controls distinguish light-row packing from output accumulation. The separate-output control is a proxy for extra state traffic. The original implementation of the paper's “w/o Fuse” variant is unavailable. If a measured policy selects no splits or no fusions, removing that option can leave the schedule unchanged.

### Compare external baselines

PyTorch SDPA is built in. For [xFormers](https://github.com/facebookresearch/xformers) and [MIT Han Lab Block Sparse Attention](https://github.com/mit-han-lab/Block-Sparse-Attention), install compatible versions from their respective projects. Optional adapters import these packages only when requested. Record the exact revisions used. Baseline API compatibility needs to be checked in the target environment.

```bash
python -m benchmarks.operator --config configs/fixed.json --model bigbird \
  --size 3072 --block 128 --backend triton --device cuda \
  --methods full sdpa xformers bsa --out runs/baselines
```

All methods in this invocation use the same 128 × 128 block mask. Changing block size changes the generated workload. SDPA and xFormers use dense mask or bias tensors here. The dense size guard is expressed in batch × heads × query tokens × key tokens. Avoid dense controls on long sequences and high-resolution images. For very large global nets, the pairwise control also limits the size of its clique expansion.

## Evaluate a trained model

[model_eval.py](../benchmarks/model_eval.py) accepts an importable local adapter. The adapter owns checkpoint loading, preprocessing, model integration, and the choice of sparse backend. It must implement the following functions for the selected mode.

| Function | Contract |
| --- | --- |
| `load(method, device)` | Return a model with `.eval()` and a finite iterable of evaluation samples |
| `forward(model, item)` | Run one complete inference for forward timing |
| `predict(model, item)` and `label(item)` | Return the predicted and true candidate or class IDs for accuracy |
| `prompt(item)` | Return a single tokenized prompt as a tensor |
| `next_token(model, ids, use_cache=False)` | Return one token tensor from a full-context pass with the specified decoding head |

For a module named `lab_adapter`, example commands are

```bash
python -m benchmarks.model_eval --adapter lab_adapter --method full \
  --mode forward --out runs/model/forward.json
python -m benchmarks.model_eval --adapter lab_adapter --method full \
  --mode accuracy --out runs/model/accuracy.json
python -m benchmarks.model_eval --adapter lab_adapter --method full \
  --mode decode --out runs/model/decode.json
```

The repository does not ship a module named `lab_adapter`. The original checkpoints, data splits, preprocessing, training recipes and decoding heads are required to reproduce the model-level numbers. A stock encoder checkpoint alone does not specify a generation protocol. Keep evaluation inputs identical across methods. For accuracy, return scalar IDs for one question or image per sample. The harness computes the percentage of exact ID matches.

The decode timer includes prompt preparation inside each timed call, truncates inputs to 4,096 tokens, appends one token at each of 12 steps and reports the mean total per prompt. Use identical adapters and preparation boundaries across methods. Supply a stable evaluation subset since the harness collects the supplied iterable before timing.

## Plot transcribed results

```bash
python -m benchmarks.plot --paper --out runs/paper/figure3.png
```

This command plots the values transcribed from Figure 3. It performs no inference or profiling. The original figure embedded in the README is a separate extraction from the manuscript.
