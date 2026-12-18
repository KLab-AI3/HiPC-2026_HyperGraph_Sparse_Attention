"""Plot a single operator run or the paper's transcribed end-to-end latencies."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="latency.csv from benchmarks.operator")
    src.add_argument("--paper", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    values = defaultdict(dict)
    methods = []
    path = args.run or Path("results/paper/latency.csv")
    with path.open() as f:
        for row in csv.DictReader(f):
            if args.paper:
                key = (row["model"], row["input"])
                data = {
                    "SDPA": row["sdpa_ms"],
                    "BSA": row["bsa_ms"],
                    "xFormers": row["xformers_ms"],
                    "Ours": row["ours_ms"],
                }
            else:
                key = (row["model"], row["size"])
                data = {row["method"]: row["mean_ms"]}
            for name, time in data.items():
                if name not in methods:
                    methods.append(name)
                values[key][name] = float(time)
    models = list(dict.fromkeys(model for model, _ in values))
    if not models:
        p.error("no latency observations")
    ncols = min(2, len(models))
    nrows = math.ceil(len(models) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 3.6 * nrows + 1), squeeze=False)
    colors = [
        "#357e91",
        "#df8842",
        "#6d9146",
        "#aa3940",
        "#7b67a6",
        "#5b6c7b",
        "#baa236",
        "#794f3a",
        "#3dacc5",
    ]
    for ax, model in zip(axes.flat, models):
        keys = [key for key in values if key[0] == model]
        width = 0.82 / len(methods)
        for i, name in enumerate(methods):
            x = [j + (i - (len(methods) - 1) / 2) * width for j in range(len(keys))]
            ax.bar(
                x,
                [values[key].get(name, float("nan")) for key in keys],
                width,
                color=colors[i % len(colors)],
                label=name,
            )
        ax.set_xticks(
            range(len(keys)), [key[1] for key in keys], rotation=40 if len(keys) > 4 else 0
        )
        ax.set_ylabel("Latency (ms)")
        ax.set_title(model.replace("_", " "))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.23)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(models) :]:
        ax.set_visible(False)
    fig.suptitle(
        "HiPC 2026 · Reported end-to-end latency"
        if args.paper
        else "Measured attention operator latency",
        weight="bold",
        y=0.99,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=min(5, len(methods)),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84 if nrows > 1 else 0.76))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
