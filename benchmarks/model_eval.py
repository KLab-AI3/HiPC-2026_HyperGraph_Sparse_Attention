"""End-to-end evaluation for a supplied checkpoint/dataset adapter."""

import argparse
from importlib import import_module
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch


@torch.inference_mode()
def evaluate(adapter, method, mode, device, warmup, repeats):
    model, samples = adapter.load(method, device)
    model.eval()
    samples = list(samples)
    if not samples:
        raise ValueError("empty evaluation set")
    if mode == "accuracy":
        correct = sum(int(adapter.predict(model, item) == adapter.label(item)) for item in samples)
        return dict(n=len(samples), correct=correct, accuracy_percent=100 * correct / len(samples))

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def run(item):
        if mode == "decode":
            ids = adapter.prompt(item).reshape(1, -1)[:, :4096].to(device)
            if not ids.numel():
                raise ValueError("empty prompt")
            for _ in range(12):
                token = adapter.next_token(model, ids, use_cache=False)
                ids = torch.cat([ids, token.reshape(1, 1).to(ids)], dim=-1)
        else:
            adapter.forward(model, item)

    for i in range(warmup):
        run(samples[i % len(samples)])
    totals = []
    for item in samples:
        latencies = []
        for _ in range(repeats):
            sync()
            start = perf_counter()
            run(item)
            sync()
            latencies.append(1000 * (perf_counter() - start))
        totals.append(mean(latencies))
    return dict(
        n=len(samples),
        mean_ms=mean(totals),
        per_sample_ms=totals,
        steps=12 if mode == "decode" else 1,
        warmup=warmup,
        repeats=repeats,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", required=True, help="importable Python module")
    p.add_argument("--method", required=True)
    p.add_argument("--mode", choices=["accuracy", "decode", "forward"], required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.warmup < 0 or a.repeats < 1:
        p.error("use nonnegative warmup and positive repeats")
    result = evaluate(
        import_module(a.adapter), a.method, a.mode, torch.device(a.device), a.warmup, a.repeats
    )
    result.update(method=a.method, mode=a.mode, adapter=a.adapter, device=a.device)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result.get("mean_ms", result.get("accuracy_percent")))


if __name__ == "__main__":
    main()
