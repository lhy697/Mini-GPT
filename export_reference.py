import argparse
import hashlib
import json
from pathlib import Path
import struct

import torch

from export_weights import load_mini_llama, read_tensor, write_tensor
from rope import apply_rope
from tokenizer import encode


REFERENCE_MAGIC = b"MILLREF1"
HEADER = struct.Struct("<8sIII")


@torch.inference_mode()
def capture_reference(model, ids: torch.Tensor) -> dict[str, torch.Tensor]:
    captured = {}

    def capture(name):
        def hook(_module, _inputs, output):
            captured[name] = output
        return hook

    names = ["token_embedding", "final_norm"]
    suffixes = (
        "attention_norm", "attention.q_proj", "attention.k_proj", "attention.v_proj",
        "attention.attn_dropout", "attention", "ffn_norm", "ffn.gate_proj", "ffn.up_proj", "ffn", "",
    )
    for index in range(len(model.blocks)):
        names.extend(f"blocks.{index}.{suffix}".rstrip(".") for suffix in suffixes)
    modules = dict(model.named_modules())
    handles = [modules[name].register_forward_hook(capture(name)) for name in names]
    try:
        logits = model(ids)
    finally:
        for handle in handles:
            handle.remove()

    ordered = {"token_ids": ids, "token_embedding": captured["token_embedding"]}
    hidden = ordered["token_embedding"]
    positions = torch.arange(ids.size(1))
    for index, block in enumerate(model.blocks):
        prefix = f"blocks.{index}."
        attention = block.attention
        q = captured[prefix + "attention.q_proj"].unflatten(-1, (attention.n_heads, attention.head_dim)).transpose(1, 2)
        kv_shape = (attention.n_kv_heads, attention.head_dim)
        k = captured[prefix + "attention.k_proj"].unflatten(-1, kv_shape).transpose(1, 2)
        v = captured[prefix + "attention.v_proj"].unflatten(-1, kv_shape).transpose(1, 2)
        gate = captured[prefix + "ffn.gate_proj"]
        features = captured[prefix + "ffn.up_proj"]
        activated = gate * torch.sigmoid(gate)
        attention_output = captured[prefix + "attention"]
        after_attention = hidden + attention_output
        fields = {
            "attention_norm": captured[prefix + "attention_norm"],
            "q": q, "k": k, "v": v,
            "q_rope": apply_rope(q, positions), "k_rope": apply_rope(k, positions),
            "attention_weights": captured[prefix + "attention.attn_dropout"],
            "attention_output": attention_output, "after_attention": after_attention,
            "ffn_norm": captured[prefix + "ffn_norm"], "gate": gate, "up": features,
            "silu_gate": activated, "gated_features": activated * features,
            "ffn_output": captured[prefix + "ffn"], "output": captured[prefix.rstrip(".")],
        }
        torch.testing.assert_close(block.ffn_norm(after_attention), fields["ffn_norm"], atol=0, rtol=0)
        torch.testing.assert_close(block.ffn.down_proj(fields["gated_features"]), fields["ffn_output"], atol=0, rtol=0)
        ordered.update((prefix + key, value) for key, value in fields.items())
        hidden = fields["output"]
    ordered.update(final_norm=captured["final_norm"], logits=logits, greedy_next=logits[:, -1].argmax(dim=-1))
    return ordered


@torch.inference_mode()
def capture_decode_reference(model, ids: torch.Tensor, full_logits: torch.Tensor) -> list[dict]:
    cache = model.new_cache(batch_size=1, mode="dynamic")
    prefix = min(2, ids.size(1))
    chunks = [ids[:, :prefix]] + [ids[:, index:index+1] for index in range(prefix, ids.size(1))]
    steps = []
    for chunk in chunks:
        start = cache.length
        logits, _ = model(chunk, cache=cache)
        torch.testing.assert_close(logits, full_logits[:, start:cache.length], atol=1e-5, rtol=1e-4)
        layer_data = []
        for index in range(len(model.blocks)):
            keys, values = cache.layer_tensors(index)
            layer_data.append(dict(shape=list(keys.shape), keys=keys.tolist(), values=values.tolist()))
        steps.append(dict(input_ids=chunk[0].tolist(), cache_length=cache.length,
                          layers=layer_data, logits=logits.tolist()))
    return steps


def export_reference(checkpoint: Path, directory: Path, prompt: str = "rede") -> dict:
    model, config = load_mini_llama(checkpoint)
    ids = torch.tensor([encode(prompt)], dtype=torch.long)
    references = capture_reference(model, ids)
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / "golden_reference.bin"
    with binary.open("wb") as stream:
        stream.write(HEADER.pack(REFERENCE_MAGIC, 1, ids.size(1), config["n_layers"]))
        entries = [write_tensor(stream, name, value, integer=not value.is_floating_point())
                   for name, value in references.items()]
    data = binary.read_bytes()
    for entry in entries:
        torch.testing.assert_close(read_tensor(data, entry), references[entry["name"]], atol=0, rtol=0, check_dtype=False)
    manifest = dict(
        format=REFERENCE_MAGIC.decode(), version=1, header_bytes=HEADER.size, file=binary.name,
        byte_order="little", layout="row-major", file_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        prompt=prompt, token_ids=ids[0].tolist(), greedy_next=references["greedy_next"].item(), tensors=entries,
    )
    (directory / "reference_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    snapshots = capture_decode_reference(model, ids, references["logits"])
    (directory / "golden_kv_decode.json").write_text(
        json.dumps(dict(checkpoint_sha256=manifest["checkpoint_sha256"], steps=snapshots)) + "\n", encoding="utf-8"
    )
    print(f"Golden reference: {len(entries)} tensors, {len(data)} bytes, next ID {manifest['greedy_next']}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export fixed Mini LLaMA intermediate results")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/mini-llama-v1.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("exports/stage11"))
    parser.add_argument("--prompt", default="rede")
    args = parser.parse_args()
    export_reference(args.checkpoint, args.output_dir, args.prompt)
