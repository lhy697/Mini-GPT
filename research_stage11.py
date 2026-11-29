import argparse
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import torch
from torch.utils.data import DataLoader

from benchmark import device_name, measure_request, p95, summarize
from dataset import TokenWindowDataset
from export_weights import load_mini_llama
from mini_llama import MiniLLaMA
from tokenizer import encode
from train_mini_llama import MODEL_CONFIG, run_epoch


WARMUP, REPEATS = 2, 7


def profile(model, prompt, length, dtype=None):
    measurements = [
        measure_request(model, prompt, length, "preallocated", storage_dtype=dtype)[0]
        for _ in range(WARMUP + REPEATS)
    ]
    summary = summarize(measurements[WARMUP:])
    return {key: summary[key] for key in (
        "ttft_ms_p50", "tpot_ms_p50", "decode_tokens_per_second_p50",
        "cache_used_bytes", "cache_allocated_bytes",
    )}


@torch.inference_mode()
def incremental_logits(model, ids, storage_dtype):
    cache = model.new_cache(ids.size(0), mode="preallocated", storage_dtype=storage_dtype)
    prefill, _ = model(ids[:, :8], cache=cache)
    logits = [prefill]
    for position in range(8, ids.size(1)):
        step, _ = model(ids[:, position:position+1], cache=cache)
        logits.append(step)
    return torch.cat(logits, dim=1)


def compare_attention_heads(ids):
    lines = Path("data/raw.txt").read_text(encoding="utf-8").splitlines(keepends=True)
    datasets = [TokenWindowDataset(encode("".join(split)), seq_len=4) for split in (lines[:4], lines[4:])]
    results = []
    for name, kv_heads in (("MHA", 4), ("GQA", 2), ("MQA", 1)):
        torch.manual_seed(42)
        generator = torch.Generator().manual_seed(42)
        train = DataLoader(datasets[0], batch_size=2, shuffle=True, generator=generator)
        validation = DataLoader(datasets[1], batch_size=2)
        model = MiniLLaMA(**{**MODEL_CONFIG, "n_heads": 4, "n_kv_heads": kv_heads})
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        history = []
        for _ in range(6):
            history.append(dict(train=run_epoch(model, train, optimizer), val=run_epoch(model, validation)))
        assert history[-1]["train"] < history[0]["train"]
        model.block_size = 64
        with torch.inference_mode():
            full = model(ids)
            cached = incremental_logits(model, ids, torch.float32)
            torch.testing.assert_close(cached, full, atol=1e-5, rtol=1e-4)
            max_error = (cached - full).abs().max().item()
        results.append(dict(
            mode=name, query_heads=4, kv_heads=kv_heads, history=history,
            parameters=sum(p.numel() for p in model.parameters()), max_cached_logit_error=max_error,
            **profile(model, ids[:, :32], 16),
        ))
    return results


@torch.inference_mode()
def compare_storage_dtype(model, ids):
    reference = incremental_logits(model, ids, torch.float32)
    results = []
    for dtype in (torch.float32, torch.float16):
        logits = incremental_logits(model, ids, dtype)
        difference = (logits - reference).abs()
        assert torch.isfinite(logits).all()
        results.append(dict(
            dtype=str(dtype), max_logit_error=difference.max().item(), mean_logit_error=difference.mean().item(),
            argmax_matches=(logits.argmax(-1) == reference.argmax(-1)).sum().item(),
            positions=ids.size(1), **profile(model, ids[:, :32], 16, dtype),
        ))
    assert results[1]["cache_allocated_bytes"] * 2 == results[0]["cache_allocated_bytes"]
    return results


@torch.inference_mode()
def recover_cache(model, ids):
    prefix, token = ids[:, :32], ids[:, 32:33]
    reference = model(ids[:, :33])[:, -1:]

    def damage():
        cache = model.new_cache(1, mode="preallocated")
        model(prefix, cache=cache)
        for tensor in cache.layer_tensors(0):
            tensor[:, :, -8:, :].zero_()
        return cache

    damaged_logits, _ = model(token, cache=damage())
    timings = []
    recovered_error = None
    for _ in range(WARMUP + REPEATS):
        cache = damage()
        start = perf_counter_ns()
        rebuilt = model.new_cache(1, mode="preallocated")
        model(prefix, cache=rebuilt)
        for lost, recovered in zip(cache.layer_tensors(0), rebuilt.layer_tensors(0)):
            lost[:, :, -8:, :].copy_(recovered[:, :, -8:, :])
        timings.append((perf_counter_ns() - start) / 1e6)
        logits, _ = model(token, cache=cache)
        torch.testing.assert_close(logits, reference, atol=1e-5, rtol=1e-4)
        recovered_error = (logits - reference).abs().max().item()
    timings = timings[WARMUP:]
    return dict(
        prefix_tokens=32, damaged_layer=0, lost_positions=8,
        damaged_logit_error=(damaged_logits - reference).abs().max().item(),
        restored_logit_error=recovered_error, recovery_ms_p50=median(timings), recovery_ms_p95=p95(timings),
    )


def replay_requests(requests, service, batch_requests, ttft_limit, tpot_limit):
    clock = 0.0
    waiting = list(requests)
    finished = []
    while waiting:
        first = waiting.pop(0)
        request_id, arrival, prompt, output = first
        clock = max(clock, arrival)
        group = [first]
        if batch_requests:
            for request in waiting:
                if request[1] > clock:
                    break
                if request[2:] == first[2:]:
                    group.append(request)
                    waiting.remove(request)
                    break
        first_token, tpot = service[(len(group), prompt, output)]
        for request_id, arrived, _, _ in group:
            queue = clock - arrived
            finished.append(dict(id=request_id, batch=len(group), queue_ms=queue, ttft_ms=queue + first_token, tpot_ms=tpot))
        clock += first_token + tpot * (output - 1)
    assert len({request["id"] for request in finished}) == len(requests)
    return dict(
        queue_ms_p95=p95([request["queue_ms"] for request in finished]),
        ttft_ms_p95=p95([request["ttft_ms"] for request in finished]),
        tpot_ms_p95=p95([request["tpot_ms"] for request in finished]),
        tokens_per_second=sum(request[3] for request in requests) * 1000 / clock,
        meets_slo=sum(request["ttft_ms"] <= ttft_limit and request["tpot_ms"] <= tpot_limit for request in finished),
        requests=sorted(finished, key=lambda request: request["id"]),
    )


def compare_scheduling(model, generator):
    arrivals = [(0.0, 48, 16), (0.0, 48, 16), (0.4, 12, 8), (0.4, 12, 8),
                (0.8, 24, 12), (0.8, 24, 12), (1.2, 12, 8), (1.2, 12, 8)]
    requests = [(index, *request) for index, request in enumerate(arrivals)]
    service = {}
    for prompt, output in sorted({request[2:] for request in requests}):
        ids = torch.randint(256, (2, prompt), generator=generator)
        for batch in (1, 2):
            result = profile(model, ids[:batch], output)
            service[(batch, prompt, output)] = (result["ttft_ms_p50"], result["tpot_ms_p50"])
    limits = (25.0, 3.0)
    return dict(
        arrival_trace=requests, ttft_slo_ms=limits[0], tpot_slo_ms=limits[1],
        service_medians=[dict(batch=b, prompt=p, output=o, ttft_ms=ms[0], tpot_ms=ms[1])
                         for (b, p, o), ms in service.items()],
        fifo=replay_requests(requests, service, False, *limits),
        same_length_batching=replay_requests(requests, service, True, *limits),
    )


def main():
    parser = argparse.ArgumentParser(description="Run the four Mini LLaMA CPU research experiments")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/mini-llama-v1.pt"))
    parser.add_argument("--output", type=Path, default=Path("exports/stage11/research_results.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(42)
    ids = torch.randint(256, (1, 48), generator=generator)
    model, _ = load_mini_llama(args.checkpoint)
    model.block_size = 64
    results = dict(
        hardware=device_name(torch.device("cpu")), python=platform.python_version(), pytorch=str(torch.__version__),
        checkpoint=str(args.checkpoint), warmup=WARMUP, repeats=REPEATS, seed=42, cpu_threads=1,
        attention_heads=compare_attention_heads(ids), storage_dtype=compare_storage_dtype(model, ids),
        recovery=recover_cache(model, ids), scheduling=compare_scheduling(model, generator),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Completed 4 experiments: {args.output}")


if __name__ == "__main__":
    main()
