"""Run operator experiments with explicit method names and reproducible metadata."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from hipc_attention import BlockCSR, Config, DemoCosts, Limits, prepare, profile, schedule
from hipc_attention.patterns import workload
from hipc_attention.profiling import measure, signature
from .baselines import baseline


VARIANTS = {"full", "no-split", "pairwise", "no-row-fusion", "separate-output", "rowwise"}


def build(name, layout, qkv, cfg, costs, args):
    if name not in VARIANTS:
        return baseline(name, layout, *qkv, args.dense_limit), {}
    variants = {
        "no-split": dict(splits=()),
        "pairwise": dict(mode="pairwise"),
        "rowwise": dict(mode="rowwise"),
        "no-row-fusion": dict(max_fused=1),
    }
    plan = schedule(layout, costs, replace(cfg, **variants.get(name, {})))
    fn = prepare(plan, *qkv, backend=args.backend, separate=name == "separate-output")
    return lambda: fn(*qkv), plan.summary()


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.json"))
    parser.add_argument("--layout", type=Path, help="one custom BlockCSR JSON instead of patterns")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--backend", choices=["torch", "triton"], default="torch")
    parser.add_argument("--costs", choices=["measured", "demo"], default="measured")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=sorted(VARIANTS | {"sdpa", "bsa", "xformers"}),
        default=["full", "rowwise"],
    )
    parser.add_argument("--model")
    parser.add_argument("--size", type=int)
    parser.add_argument("--block", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--dense-limit", type=int, default=268435456)
    parser.add_argument("--reload-ms", type=float)
    parser.add_argument("--cache-dir", type=Path, default=Path("profiles"))
    parser.add_argument("--out", type=Path, default=Path("runs/operator"))
    parser.add_argument("--profile-only", action="store_true")
    return parser.parse_args()


@torch.inference_mode()
def main():
    args = parse()
    cfg = json.loads(args.config.read_text())
    for field in ("block", "warmup", "repeats"):
        if getattr(args, field) is not None:
            cfg[field] = getattr(args, field)
    settings = dict(cfg["scheduler"])
    settings["limits"] = Limits(**settings.get("limits", {}))
    settings["splits"] = tuple(settings.get("splits", (2, 4, 8)))
    scheduler = Config(**settings)
    if args.profile_only and args.costs == "demo":
        raise ValueError("profile-only requires measured costs")
    if args.layout:
        layout = BlockCSR.load(args.layout)
        cases = [("custom", layout.nq)]
    else:
        cases = [
            (m, size)
            for m, sizes in cfg["workloads"].items()
            for size in sizes
            if args.model in (None, m) and args.size in (None, size)
        ]
    if not cases:
        raise ValueError("no workloads match the filters")
    args.out.mkdir(exist_ok=True, parents=True)
    dtype = getattr(torch, args.dtype or ("float16" if args.device == "cuda" else "float32"))
    torch.manual_seed(cfg["seed"])
    meta = {
        "config": cfg,
        "options": vars(args),
        "torch": torch.__version__,
        "dtype": str(dtype),
        "cuda": torch.version.cuda,
        "scope": "attention operator",
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
    }
    (args.out / "environment.json").write_text(json.dumps(meta, default=str, indent=2) + "\n")
    with (args.out / "latency.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "size",
                "tokens",
                "blocks",
                "method",
                "mean_ms",
                "median_ms",
                "profile_update_ms",
                "planning_ms",
                "cost_source",
            ]
        )
        for model, size in cases:
            if not args.layout:
                layout = workload(
                    model, size, cfg["block"], cfg["seed"], **cfg.get("patterns", {}).get(model, {})
                )
            shape = (cfg["batch"], cfg["heads"])
            qkv = tuple(
                torch.randn((*shape, n, cfg["dim"]), device=args.device, dtype=dtype)
                for n in (layout.nq, layout.nk, layout.nk)
            )
            prefix = args.out / f"{model}-{size}"
            layout.save(str(prefix) + "-layout.json")
            update, costs = 0, None
            if args.profile_only or any(m in VARIANTS for m in args.methods):
                if args.costs == "measured":
                    sig = signature(layout, qkv[0], qkv[2], args.backend)
                    tag = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:16]
                    cache = args.cache_dir / f"{args.backend}-{tag}.json"
                    start = perf_counter()
                    costs = profile(
                        layout,
                        *qkv,
                        config=scheduler,
                        backend=args.backend,
                        cache=cache,
                        warmup=cfg["warmup"],
                        repeats=cfg["repeats"],
                        reload_ms=args.reload_ms,
                        sweep=cfg.get("sweep", []),
                    )
                    update = (perf_counter() - start) * 1000
                    print(f"Profile {cache} ({len(costs.records)} shapes)")
                else:
                    costs = DemoCosts()
            if args.profile_only:
                continue
            for name in args.methods:
                fn, summary = build(name, layout, qkv, scheduler, costs, args)
                times = measure(fn, qkv[0].device, cfg["warmup"], cfg["repeats"])
                row = [
                    model,
                    size,
                    layout.nq,
                    len(layout.col_idx),
                    name,
                    mean(times),
                    median(times),
                    update if summary else 0,
                    sum(summary.get("planning_ms", {}).values()),
                    summary.get("origin", "external"),
                ]
                writer.writerow(row)
                handle.flush()
                record = {"summary": summary, "samples_ms": times}
                Path(f"{prefix}-{name}.json").write_text(json.dumps(record, indent=2) + "\n")
                print(f"{model} {size} | {name} | {mean(times):.5f} ms")


if __name__ == "__main__":
    main()
