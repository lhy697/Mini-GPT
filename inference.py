import argparse

import torch

from kv_cache import KVCache
from mini_llama import MiniLLaMA
from model import MiniGPT
from tokenizer import decode, encode


def next_token_logits(
    model: torch.nn.Module, generated: torch.Tensor, block_size: int, cache: KVCache | None
) -> torch.Tensor:
    if cache is None:
        logits = model(generated[:, -block_size:])
    else:
        # 首步处理完整 prompt，后续只送入上一步生成的 token。
        context = generated if cache.length == 0 else generated[:, -1:]
        logits, _ = model(context, cache=cache)
    return logits[:, -1, :]  # (B, V)


@torch.inference_mode()
def generate(
    model: torch.nn.Module,
    prompt: str,
    *,
    block_size: int,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float = 1.0,
    seed: int = 42,
    cache_mode: str = "none",
) -> str:
    if not prompt or block_size <= 0 or max_new_tokens < 0:
        raise ValueError("Invalid prompt, block_size, or max_new_tokens")
    if not 0 <= temperature < float("inf") or not 0 < top_p <= 1:
        raise ValueError("Invalid temperature or top_p")

    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    generated = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    cache = None
    if cache_mode != "none":
        if not isinstance(model, MiniLLaMA):
            raise ValueError("KV cache is supported by Mini LLaMA")
        requested_length = generated.size(1) + max_new_tokens
        if requested_length > block_size:
            raise ValueError(f"KV cache capacity {block_size}, requested length {requested_length}")
        cache = model.new_cache(batch_size=1, mode=cache_mode, capacity=block_size)

    for _ in range(max_new_tokens):
        logits = next_token_logits(model, generated, block_size, cache)

        if temperature == 0:
            next_token = logits.argmax(dim=-1, keepdim=True)
        else:
            k = logits.size(-1) if top_k is None else top_k
            if not 1 <= k <= logits.size(-1):
                raise ValueError("top_k must be between 1 and vocab_size")

            candidate_logits, candidate_ids = logits.topk(k, dim=-1)
            candidate_logits = (candidate_logits - candidate_logits[:, :1]) / temperature

            if top_p < 1.0:
                cumulative = candidate_logits.softmax(dim=-1).cumsum(dim=-1)
                previous_mass = torch.cat(
                    (torch.zeros_like(cumulative[:, :1]), cumulative[:, :-1]),
                    dim=-1,
                )
                candidate_logits = candidate_logits.masked_fill(
                    previous_mass >= top_p, float("-inf")
                )

            probs = candidate_logits.softmax(dim=-1)
            choice = torch.multinomial(probs, num_samples=1, generator=generator)
            next_token = candidate_ids.gather(dim=-1, index=choice)

        generated = torch.cat((generated, next_token), dim=1)

    return decode(generated[0].tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with Mini GPT or Mini LLaMA")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kv-cache", choices=("none", "dynamic", "preallocated"), default="none")
    args = parser.parse_args()

    try:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        config = saved["model_config"]
        model_type = saved.get("model_type", "mini_gpt")
        model_class = {"mini_gpt": MiniGPT, "mini_llama": MiniLLaMA}.get(model_type)
        if model_class is None:
            raise ValueError(f"Unsupported checkpoint model_type: {model_type}")
        model = model_class(**config)
        model.load_state_dict(saved["model_state"])
        model.eval()

        text = generate(
            model,
            args.prompt,
            block_size=config["block_size"],
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
            cache_mode=args.kv_cache,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    print(text)


if __name__ == "__main__":
    main()
