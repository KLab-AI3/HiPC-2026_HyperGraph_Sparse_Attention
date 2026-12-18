"""Offline shape profiling. Cache entries survive changes of the sparse mask."""

from itertools import product
from pathlib import Path
from statistics import mean
from time import perf_counter
import platform

import torch

from .costs import Profile, Record, key
from .layout import BlockCSR
from .planner import Chunk, Config, Group, Plan, Task, intervals
from .runtime import _chunk, _finish, check_inputs, merge


def signature(layout, q, v, backend):
    device = q.device
    result = dict(
        bq=layout.bq,
        bk=layout.bk,
        d=q.size(-1),
        dv=v.size(-1),
        dtype=str(q.dtype),
        backend=backend,
        torch=str(torch.__version__),
        device_type=device.type,
        schema=1,
    )
    if q.is_cuda:
        result.update(
            device=torch.cuda.get_device_name(device),
            capability=list(torch.cuda.get_device_capability(device)),
            cuda=torch.version.cuda,
        )
    else:
        result.update(
            device=platform.processor() or platform.machine(), threads=torch.get_num_threads()
        )
    if backend == "triton":
        import triton

        result.update(triton=triton.__version__)
    return result


def measure(fn, device, warmup=10, repeats=100):
    """Return all synchronized per-call times in milliseconds."""
    if warmup < 0 or repeats < 1:
        raise ValueError("invalid timing counts")
    device = torch.device(device)
    for _ in range(warmup):
        fn()
    samples = []
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            for _ in range(repeats):
                start.record()
                fn()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
    else:
        for _ in range(repeats):
            start = perf_counter()
            fn()
            samples.append((perf_counter() - start) * 1000)
    return samples


def shapes(layout, cfg, sweep):
    degrees = {len(layout.keys(i)) for i in range(layout.nrows)} - {0}
    degrees.update(sweep)
    if any(type(d) is not int or d < 1 for d in degrees):
        raise ValueError("degrees must be positive integers")
    result = {("single", (1,)), ("single", (2,))}
    for d in degrees:
        result.add(("single", (d,)))
        for p in cfg.splits:
            if p <= d:
                result.add(("reduce", (p,)))
                for a, b in intervals(d, p):
                    result.add(("partial", (b - a,)))
    light = sorted(d for d in degrees if d <= cfg.light_degree)
    for n in range(2, min(cfg.slots, cfg.max_fused) + 1):
        result.update(("fused", sizes) for sizes in product(light, repeat=n))
    return sorted(result)


def _sample(kind, sizes, ref, q, v, backend, generator):
    """Produce a one-task closure, excluding metadata construction from timing."""
    rows = len(sizes) if kind == "fused" else 1
    count = sizes[0] if kind == "reduce" else 0
    # Rows reuse a common K/V prefix. Overlap is not part of this profile key.
    lists = [range(n) for n in sizes]
    layout = BlockCSR.from_rows(
        lists, nq=rows * ref.bq, nk=max(sizes) * ref.bk, bq=ref.bq, bk=ref.bk
    )
    sizes_qkv = ((layout.nq, q.size(-1)), (layout.nk, q.size(-1)), (layout.nk, v.size(-1)))
    a, b, c = [
        torch.randn((1, 1, n, d), device=q.device, dtype=q.dtype, generator=generator)
        for n, d in sizes_qkv
    ]
    chunks = tuple(Chunk(i, 0, n, 0 if kind == "partial" else -1) for i, n in enumerate(sizes))
    if backend == "torch":
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        a, b, c = [x.to(dtype) for x in (a, b, c)]
        scale = q.size(-1) ** -0.5
        if count:
            states = [_chunk(layout, Chunk(0, i, i + 1), a, b, c, scale) for i in range(count)]

            def run():
                result = None
                for s in states:
                    result = merge(result, s)
                return _finish(result)
        else:

            def run():
                values = [_chunk(layout, chunk, a, b, c, scale) for chunk in chunks]
                return values if kind == "partial" else [_finish(s) for s in values]

        return run, {}
    if backend != "triton":
        raise ValueError(backend)
    from .triton_backend import Prepared

    if count:
        groups = (Group(0, 0, count),)
        waves = ()
    else:
        groups = (Group(0, 0, 1),) if kind == "partial" else ()
        waves = ((Task(kind, chunks),),)
    stub = Plan(layout, waves, groups, None, 0.0, "ms", "microbenchmark", {}, Config(), {})
    runner = Prepared(stub, a, b, c)
    out, state = runner.buffers()
    if count:
        state.fill_(1.0)

        def run():
            return runner.reduction_kernel(out, state)
    else:

        def run():
            return runner.segment_kernel(runner.launches[0], a, b, c, out, state)

    compiled = run()
    meta = getattr(compiled, "metadata", None)
    return run, dict(
        shared_bytes=getattr(meta, "shared", None),
        registers_per_thread=getattr(compiled, "n_regs", None),
        warps=4,
    )


@torch.inference_mode()
def profile(
    layout,
    q,
    k,
    v,
    *,
    config=Config(),
    backend="torch",
    cache=None,
    sweep=(),
    warmup=10,
    repeats=100,
    reload_ms=None,
):
    """Time previously unseen shapes. Use one cache per device/software signature."""
    from contextlib import nullcontext

    check_inputs(layout, q, k, v)
    sig = signature(layout, q, v, backend)
    if cache is not None and Path(cache).exists():
        table = Profile.load(cache)
        if table.signature != sig or table.origin != "measured" or table.units != "ms":
            raise ValueError("incompatible profile cache, select a new path")
    else:
        table = Profile(sig)
    generator = torch.Generator(device=q.device).manual_seed(17)
    ctx = torch.cuda.device(q.device) if q.is_cuda else nullcontext()
    with ctx:
        for kind, sizes in shapes(layout, config, sweep):
            tag = key(kind, sizes)
            if tag in table.records:
                continue
            try:
                fn, resources = _sample(kind, sizes, layout, q, v, backend, generator)
                latency = mean(measure(fn, q.device, warmup, repeats))
                table.records[tag] = Record(latency, **resources)
            except Exception as exc:
                # Only an explicit Triton resource failure denotes an infeasible shape.
                if backend != "triton" or type(exc).__name__ != "OutOfResources":
                    raise
                table.records[tag] = Record(0.0, feasible=False)
    # Measured marginal task cost is a proxy, not an isolated cache-miss measurement.
    if reload_ms is None:
        one, two = (table.cost("single", d) for d in (1, 2))
        table.reload_cost = max(0.0, two - one) if two < float("inf") else 0.0
    elif reload_ms >= 0 and reload_ms < float("inf"):
        table.reload_cost = float(reload_ms)
    else:
        raise ValueError("reload_ms must be finite and nonnegative")
    if cache is not None:
        table.save(cache)
    return table
