import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Mini LLaMA benchmark curves")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--new-tokens", type=int, default=32)
    args = parser.parse_args()
    with (args.directory / "benchmark.csv").open(encoding="utf-8", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if int(row["batch"]) == args.batch and int(row["new_tokens"]) == args.new_tokens
        ]
    if not rows:
        parser.error("no rows for that batch size and output length")
    metadata = json.loads((args.directory / "environment.json").read_text(encoding="utf-8"))

    styles = (
        ("none", "No cache", "#526175", "o"),
        ("dynamic", "Dynamic", "#077968", "s"),
        ("preallocated", "Preallocated", "#8a5324", "^"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    device = metadata["device"].upper()
    fig.suptitle(f"Mini LLaMA {device} benchmark  |  batch {args.batch}  |  {args.new_tokens} output tokens", fontsize=15)
    for mode, label, color, marker in styles:
        samples = sorted(
            (row for row in rows if row["mode"] == mode), key=lambda row: int(row["prompt_tokens"])
        )
        prompts = [int(row["prompt_tokens"]) for row in samples]
        for ax, metric, title in zip(axes, ("ttft_ms", "tpot_ms"), ("Time to first token", "Mean Decode interval")):
            p50 = [float(row[f"{metric}_p50"]) for row in samples]
            p95 = [float(row[f"{metric}_p95"]) for row in samples]
            ax.plot(prompts, p50, marker=marker, color=color, label=label)
            ax.fill_between(prompts, p50, p95, color=color, alpha=0.12)
            ax.set(title=title, xlabel="Prompt tokens", ylabel="Milliseconds")

        cached_positions = [length + args.new_tokens - 1 for length in prompts]
        allocated = [int(row["cache_allocated_bytes"]) / 1024 for row in samples]
        memory_label = "Dynamic allocation / valid KV" if mode == "dynamic" else label
        axes[2].plot(cached_positions, allocated, marker=marker, color=color, label=memory_label)

    axes[2].set(title="KV tensor storage", xlabel="Positions processed per sequence", ylabel="KiB")
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
    fig.supxlabel("Latency lines show medians. Shading spans the median to P95.", fontsize=10)
    fig.savefig(args.directory / "benchmark_curves.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
