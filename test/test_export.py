import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from export_reference import export_reference
from export_weights import HEADER, export_weights, read_tensor
from mini_llama import MiniLLaMA


torch.manual_seed(42)
config = dict(vocab_size=256, block_size=4, d_model=8, n_heads=4, n_kv_heads=2, d_ff=24, n_layers=1)
model = MiniLLaMA(**config).eval()
with TemporaryDirectory() as directory:
    directory = Path(directory)
    checkpoint = directory / "checkpoint.pt"
    torch.save(dict(model_type="mini_llama", model_config=config, model_state=model.state_dict()), checkpoint)
    weights = export_weights(checkpoint, directory)
    golden = export_reference(checkpoint, directory)
    assert weights["tensors"][0]["offset"] == HEADER.size
    for manifest in (weights, golden):
        data = (directory / manifest["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == manifest["sha256"]
        offset = manifest["header_bytes"]
        for entry in manifest["tensors"]:
            assert entry["offset"] == offset
            assert list(read_tensor(data, entry).shape) == entry["shape"]
            offset += entry["nbytes"]
        assert offset == manifest["file_bytes"] == len(data)
    snapshots = json.loads((directory / "golden_kv_decode.json").read_text())["steps"]
    assert [step["cache_length"] for step in snapshots] == [2, 3, 4]
    assert snapshots[-1]["layers"][0]["shape"] == [1, 2, 4, 2]

ids = torch.tensor([[114, 101, 100, 101]])
with torch.inference_mode():
    expected = model(ids)
    for mode in ("dynamic", "preallocated"):
        for dtype in (torch.float32, torch.float16):
            cache = model.new_cache(1, mode=mode, storage_dtype=dtype)
            model(ids[:, :3], cache=cache)
            logits, _ = model(ids[:, 3:], cache=cache)
            tolerance = 2e-3 if dtype == torch.float16 else 1e-5
            torch.testing.assert_close(logits, expected[:, 3:], atol=tolerance, rtol=tolerance)
            assert cache.layer_tensors(0)[0].dtype == dtype
            assert cache.used_bytes == 2 * 2 * 4 * 2 * dtype.itemsize
            cache.reset()
            assert cache.used_bytes == 0

print("权重、Golden Reference、GQA 和 FP16 缓存检查通过")
