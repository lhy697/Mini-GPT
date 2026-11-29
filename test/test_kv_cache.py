import torch

from inference import generate
from mini_llama import MiniLLaMA


# K/V × 层数 × batch × 头数 × 每头维度 × float32 字节数。
BYTES_PER_POSITION = 2 * 2 * 2 * 2 * 4 * 4


def expect_error(error_type, message, call):
    try:
        call()
    except error_type as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"Expected {error_type.__name__}: {message}")


def check_chunks(model, tokens, expected, mode, chunk_sizes):
    cache = model.new_cache(batch_size=tokens.size(0), mode=mode)
    assert cache.length == cache.used_bytes == 0
    assert cache.allocated_bytes == (8 * BYTES_PER_POSITION if mode == "preallocated" else 0)

    start = 0
    outputs = []
    storage_pointers = None
    for size in chunk_sizes:
        end = start + size
        logits, updated = model(tokens[:, start:end], cache=cache)
        assert updated is cache and cache.length == end
        assert logits.shape == (2, size, 256)
        assert cache.used_bytes == end * BYTES_PER_POSITION
        assert cache.allocated_bytes == (8 if mode == "preallocated" else end) * BYTES_PER_POSITION
        for layer_index in range(2):
            keys, values = cache.layer_tensors(layer_index)
            assert keys.shape == values.shape == (2, 2, end, 4)
            assert keys.dtype == values.dtype == torch.float32
            assert keys.device == values.device == tokens.device
        if mode == "preallocated":
            pointers = tuple(tensor.data_ptr() for tensor in cache.layer_tensors(0))
            if storage_pointers is not None:
                assert pointers == storage_pointers
            storage_pointers = pointers
        outputs.append(logits)
        start = end

    actual = torch.cat(outputs, dim=1)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    assert torch.equal(actual.argmax(dim=-1), expected.argmax(dim=-1))
    return actual


def fail_on_next_layer(_module, _args):
    raise RuntimeError("interrupted after the first layer wrote its cache")


@torch.inference_mode()
def check_cache_modes(model, tokens):
    expected = model(tokens)
    chunked = []
    for mode in ("dynamic", "preallocated"):
        check_chunks(model, tokens, expected, mode, [1] * 8)  # 逐 token
        check_chunks(model, tokens, expected, mode, [3, 1, 1, 1, 1, 1])  # Prefill 后 Decode
        chunked.append(check_chunks(model, tokens, expected, mode, [3, 2, 3]))

        cache = model.new_cache(batch_size=2, mode=mode, capacity=4)
        model(tokens[:, :3], cache=cache)
        expect_error(ValueError, "capacity 4", lambda: model(tokens[:, 3:5], cache=cache))
        expect_error(ValueError, "batch size", lambda: model(tokens[:1, 3:4], cache=cache))
        expect_error(
            ValueError,
            "position_ids",
            lambda: model(tokens[:, 3:4], cache=cache, position_ids=torch.tensor([0])),
        )
        assert cache.length == 3

        prefix = [tensor.clone() for tensor in cache.layer_tensors(0)]
        handle = model.blocks[1].register_forward_pre_hook(fail_on_next_layer)
        try:
            expect_error(RuntimeError, "interrupted", lambda: model(tokens[:, 3:4], cache=cache))
        finally:
            handle.remove()
        assert cache.length == 3
        for actual, previous in zip(cache.layer_tensors(0), prefix):
            torch.testing.assert_close(actual, previous, atol=0, rtol=0)

        decode_logits, _ = model(tokens[:, 3:4], cache=cache, position_ids=torch.tensor([3]))
        torch.testing.assert_close(decode_logits, expected[:, 3:4], atol=1e-5, rtol=1e-4)
        cache.reset()
        assert cache.length == cache.used_bytes == 0
        assert cache.layer_tensors(0) is None
        assert cache.allocated_bytes == (4 * BYTES_PER_POSITION if mode == "preallocated" else 0)
        other_request = tokens.flip(1)[:, :4]
        fresh_logits, _ = model(other_request, cache=cache)
        torch.testing.assert_close(fresh_logits, model(other_request), atol=1e-5, rtol=1e-4)

    torch.testing.assert_close(*chunked, atol=1e-5, rtol=1e-4)


torch.manual_seed(42)
model = MiniLLaMA(
    vocab_size=256, block_size=8, d_model=8, n_heads=2, d_ff=24, n_layers=2, dropout=0.1
).eval()
tokens = torch.randint(256, (2, 8))
check_cache_modes(model, tokens)

options = dict(block_size=8, max_new_tokens=5, temperature=0)
reference = generate(model, "red", **options)
for mode in ("dynamic", "preallocated"):
    assert generate(model, "red", cache_mode=mode, **options) == reference
expect_error(ValueError, "capacity 8", lambda: generate(model, "reds", cache_mode="dynamic", **options))
expect_error(ValueError, "disabled gradients", lambda: model(tokens, cache=model.new_cache(2)))
with torch.no_grad():
    model.train()
    expect_error(ValueError, "eval()", lambda: model(tokens, cache=model.new_cache(2)))
    model.eval()

print("KV Cache 检查通过，覆盖逐 token、分块 Prefill、Decode、回滚、重置及容量")
