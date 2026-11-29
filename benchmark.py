import argparse
import csv
from dataclasses import dataclass
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
from statistics import median, quantiles
from time import perf_counter_ns

import torch

from inference import next_token_logits
from mini_llama import MiniLLaMA


MODES = ("none", "dynamic", "preallocated")


@dataclass
class Measurement:
    prefill_ms: float
    ttft_ms: float
    tpot_ms: float
    itl_ms: list[float]
    decode_tokens_per_second: float
    cache_used_bytes: int
    cache_allocated_bytes: int
    peak_gpu_allocated_bytes: int | None
    peak_gpu_reserved_bytes: int | None


def ready_time_ns(device: torch.device) -> int:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter_ns()


@torch.inference_mode()
def measure_request(
    model: MiniLLaMA, prompt_ids: torch.Tensor, new_tokens: int, mode: str,
    *, storage_dtype: torch.dtype | None = None,
) -> tuple[Measurement, torch.Tensor]:
    device = prompt_ids.device
    batch_size = prompt_ids.size(0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = ready_time_ns(device)
    cache = None if mode == "none" else model.new_cache(batch_size, mode=mode, storage_dtype=storage_dtype)

    prefill_start = perf_counter_ns()
    logits = next_token_logits(model, prompt_ids, model.block_size, cache)
    prefill_end = ready_time_ns(device)
    generated = torch.cat((prompt_ids, logits.argmax(dim=-1, keepdim=True)), dim=1)
    token_ready_times = [ready_time_ns(device)]

    for _ in range(new_tokens - 1):
        logits = next_token_logits(model, generated, model.block_size, cache)
        generated = torch.cat((generated, logits.argmax(dim=-1, keepdim=True)), dim=1)
        token_ready_times.append(ready_time_ns(device))

    first_ready, last_ready = token_ready_times[0], token_ready_times[-1]
    decode_ns = last_ready - first_ready
    measurements = Measurement(
        prefill_ms=(prefill_end - prefill_start) / 1e6,
        ttft_ms=(first_ready - start) / 1e6,
        tpot_ms=decode_ns / (new_tokens - 1) / 1e6,
        itl_ms=[(end - begin) / 1e6 for begin, end in zip(token_ready_times, token_ready_times[1:])],
        decode_tokens_per_second=batch_size * (new_tokens - 1) * 1e9 / decode_ns,
        cache_used_bytes=0 if cache is None else cache.used_bytes,
        cache_allocated_bytes=0 if cache is None else cache.allocated_bytes,
        peak_gpu_allocated_bytes=(torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None),
        peak_gpu_reserved_bytes=(torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None),
    )
    # 设备到主机拷贝在计时区间和显存取样之后，仅用于结果对齐。
    return measurements, generated.cpu()


def p95(values: list[float]) -> float:
    if len(values) == 1:
        return values[0]
    return quantiles(values, n=100, method="inclusive")[94]


def summarize(samples: list[Measurement]) -> dict[str, float | int | None]:
    summary = {}
    for metric in ("prefill_ms", "ttft_ms", "tpot_ms", "decode_tokens_per_second"):
        values = [getattr(sample, metric) for sample in samples]
        summary[f"{metric}_p50"] = median(values)
        summary[f"{metric}_p95"] = p95(values)
    token_intervals = [interval for sample in samples for interval in sample.itl_ms]
    summary["itl_ms_p50"] = median(token_intervals)
    summary["itl_ms_p95"] = p95(token_intervals)
    summary["cache_used_bytes"] = samples[0].cache_used_bytes
    summary["cache_allocated_bytes"] = samples[0].cache_allocated_bytes
    for metric in ("peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes"):
        values = [getattr(sample, metric) for sample in samples if getattr(sample, metric) is not None]
        summary[metric] = max(values, default=None)
    return summary


def compare_modes(
    model: MiniLLaMA, prompt_ids: torch.Tensor, new_tokens: int, warmup: int, repeats: int
) -> dict[str, dict[str, float | int | None]]:
    samples: dict[str, list[Measurement]] = {mode: [] for mode in MODES}
    reference_tokens = None
    for run in range(warmup + repeats):
        offset = run % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            measurement, output_tokens = measure_request(model, prompt_ids, new_tokens, mode)
            if reference_tokens is None:
                reference_tokens = output_tokens
            elif not torch.equal(reference_tokens, output_tokens):
                raise RuntimeError(f"Greedy token IDs differ for {mode}")
            if run >= warmup:
                samples[mode].append(measurement)
    return {mode: summarize(timings) for mode, timings in samples.items()}


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Mini LLaMA with three KV cache modes")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/mini-llama-v1.pt"))
    parser.add_argument("--device", type=torch.device, default=torch.device("cpu"))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--prompt-lengths", type=int, nargs="+", default=[8, 16, 32, 64, 96])
    parser.add_argument("--new-tokens", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.device.type not in ("cpu", "cuda") or (args.device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("select cpu or an available cuda device")
    if min(*args.batch_sizes, *args.prompt_lengths, args.repeats, args.threads) < 1 or args.warmup < 0:
        parser.error("lengths, batch sizes, repeats and threads must be positive; warmup can be zero")
    if min(args.new_tokens) < 2:
        parser.error("--new-tokens must be at least 2 for Decode metrics")
    output_dir = args.output_dir or Path(f"benchmarks/stage11_1_{args.device.type}")

    torch.set_num_threads(args.threads)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved.get("model_type") != "mini_llama":
        parser.error("expected a Mini LLaMA checkpoint")
    capacity = max(args.prompt_lengths) + max(args.new_tokens)
    config = {**saved["model_config"], "block_size": capacity}
    model = MiniLLaMA(**config)
    model.load_state_dict(saved["model_state"])
    model.to(device=args.device, dtype=torch.float32).eval()
    generator = torch.Generator().manual_seed(args.seed)

    rows = []
    for batch, prompt_length, new_tokens in product(args.batch_sizes, args.prompt_lengths, args.new_tokens):
        prompt = torch.randint(config["vocab_size"], (batch, prompt_length), generator=generator).to(args.device)
        measurements = compare_modes(model, prompt, new_tokens, args.warmup, args.repeats)
        for mode, values in measurements.items():
            rows.append(dict(batch=batch, prompt_tokens=prompt_length, new_tokens=new_tokens, mode=mode, **values))
        print(f"B={batch} prompt={prompt_length} new={new_tokens} done", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "benchmark.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = dict(
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        source_block_size=saved["model_config"]["block_size"],
        benchmark_config=config,
        python=platform.python_version(),
        pytorch=str(torch.__version__),
        os=platform.platform(),
        hardware=device_name(args.device),
        device=str(args.device),
        dtype="float32",
        cpu_threads=args.threads,
        seed=args.seed,
        warmup=args.warmup,
        repeats=args.repeats,
        batch_sizes=args.batch_sizes,
        prompt_lengths=args.prompt_lengths,
        new_tokens=args.new_tokens,
        timing="perf_counter_ns, synchronized at sample points on CUDA",
        token_selection="greedy comparison across all modes, warmup and measured runs",
    )
    (output_dir / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} result rows to {output_dir}")


if __name__ == "__main__":
    main()
