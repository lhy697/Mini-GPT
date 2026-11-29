import torch

from model import MiniGPT

torch.manual_seed(42)
model = MiniGPT(
    vocab_size=11,
    block_size=8,
    d_model=8,
    n_heads=2,
    d_ff=32,
    n_layers=2,
).eval()

with torch.no_grad():
    token_ids = torch.randint(11, (2, 5))
    logits = model(token_ids)

assert logits.shape == (2, 5, 11)
assert torch.isfinite(logits).all()

print("输入 token IDs", token_ids.tolist())
print("输出 logits 形状", tuple(logits.shape))
print("第一条序列最后位置的 logits", logits[0, -1].tolist())
