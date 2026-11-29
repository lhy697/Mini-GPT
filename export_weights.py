import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import struct

import torch

from mini_llama import MiniLLaMA
from rope import ROPE_BASE


WEIGHT_MAGIC = b"MILLAW01"
HEADER = struct.Struct("<8s10I2f")
LAYER_WEIGHTS = (
    "attention_norm.gamma", "attention.q_proj.weight", "attention.k_proj.weight",
    "attention.v_proj.weight", "attention.out_proj.weight", "ffn_norm.gamma",
    "ffn.gate_proj.weight", "ffn.up_proj.weight", "ffn.down_proj.weight",
)


def load_mini_llama(path: Path) -> tuple[MiniLLaMA, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("model_type") != "mini_llama":
        raise ValueError("expected a Mini LLaMA checkpoint")
    model = MiniLLaMA(**saved["model_config"]).float().eval()
    model.load_state_dict(saved["model_state"], strict=True)
    return model, saved["model_config"]


def write_tensor(stream, name: str, tensor: torch.Tensor, *, integer: bool = False) -> dict:
    dtype, code = ("int32", "i") if integer else ("float32", "f")
    values = tensor.detach().cpu().to(torch.int32 if integer else torch.float32).contiguous()
    offset = stream.tell()
    payload = struct.pack(f"<{values.numel()}{code}", *values.view(-1).tolist())
    stream.write(payload)
    return dict(name=name, shape=list(values.shape), dtype=dtype, offset=offset, nbytes=len(payload))


def read_tensor(data: bytes, entry: dict) -> torch.Tensor:
    count = prod(entry["shape"])
    dtype, code = {"float32": (torch.float32, "f"), "int32": (torch.int32, "i")}[entry["dtype"]]
    offset, nbytes = entry["offset"], entry["nbytes"]
    if nbytes != 4 * count or offset < 0 or offset + nbytes > len(data):
        raise ValueError(f"invalid byte range for {entry['name']}")
    values = struct.unpack_from(f"<{count}{code}", data, offset)
    return torch.tensor(values, dtype=dtype).reshape(entry["shape"])


def export_weights(checkpoint: Path, directory: Path) -> dict:
    model, config = load_mini_llama(checkpoint)
    weights = model.state_dict()
    layers = config["n_layers"]
    kv_heads = model.blocks[0].attention.n_kv_heads
    eps = model.final_norm.eps
    names = ["token_embedding.weight"]
    names.extend(f"blocks.{i}.{suffix}" for i in range(layers) for suffix in LAYER_WEIGHTS)
    names.extend(("final_norm.gamma", "lm_head.weight"))
    if set(names) != set(weights):
        raise ValueError("model tensors do not match the version 1 format")
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / "mini_llama_weights.bin"
    header = HEADER.pack(
        WEIGHT_MAGIC, 1, HEADER.size, config["vocab_size"], config["block_size"],
        config["d_model"], layers, config["n_heads"], kv_heads, config["d_ff"], 0, eps, ROPE_BASE,
    )
    with binary.open("wb") as stream:
        stream.write(header)
        entries = [write_tensor(stream, name, weights[name]) for name in names]

    data = binary.read_bytes()
    if data[:HEADER.size] != header or len(data) != HEADER.size + sum(row["nbytes"] for row in entries):
        raise ValueError("invalid header or file size after export")
    for entry in entries:
        torch.testing.assert_close(read_tensor(data, entry), weights[entry["name"]], atol=0, rtol=0)

    manifest = dict(
        format=WEIGHT_MAGIC.decode(), version=1, header_bytes=HEADER.size,
        byte_order="little", layout="row-major", file=binary.name, file_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        config={**config, "n_kv_heads": kv_heads}, rms_eps=eps, rope_base=ROPE_BASE,
        rope_pairing="adjacent", tied_weights=False, tensors=entries,
    )
    (directory / "weights_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Weights: {len(entries)} tensors, {len(data)} bytes, exact FP32 round trip")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Mini LLaMA weights for C")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/mini-llama-v1.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("exports/stage11"))
    args = parser.parse_args()
    export_weights(args.checkpoint, args.output_dir)
