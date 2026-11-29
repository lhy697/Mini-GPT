import torch
from block import TransformerBlock

torch.manual_seed(42)
block = TransformerBlock(d_model=8, n_heads=2, d_ff=32, dropout=0.1)
block.eval()

x = torch.randn(2, 5, 8, requires_grad=True)
y = block(x)
assert y.shape == x.shape
assert torch.isfinite(y).all()

# 改动最后一个位置，前四个位置的输出应保持一致。
with torch.no_grad():
    changed = x.clone()
    changed[:, -1] = torch.randn(2, 8)
    torch.testing.assert_close(y[:, :-1], block(changed)[:, :-1])

y.square().mean().backward()
assert x.grad is not None and torch.isfinite(x.grad).all()
for name, parameter in block.named_parameters():
    assert parameter.grad is not None, name
    assert torch.isfinite(parameter.grad).all(), name