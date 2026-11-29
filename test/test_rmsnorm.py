import torch
from torch import nn

from normalization import RMSNorm

torch.manual_seed(42)
x = (torch.randn(2, 5, 8) + 2).requires_grad_()
layer = RMSNorm(8)
reference = nn.RMSNorm(8, eps=layer.eps)

with torch.no_grad():
    layer.gamma.copy_(torch.linspace(0.5, 1.5, 8))
    reference.weight.copy_(layer.gamma)
    expected = reference(x)

y = layer(x)
assert y.shape == (2, 5, 8)
torch.testing.assert_close(y, expected)

zero_input = torch.zeros_like(x)
torch.testing.assert_close(layer(zero_input), zero_input)

y.square().mean().backward()
assert x.grad is not None and torch.isfinite(x.grad).all()
assert layer.gamma.grad is not None and torch.isfinite(layer.gamma.grad).all()

print("RMSNorm 检查通过")
