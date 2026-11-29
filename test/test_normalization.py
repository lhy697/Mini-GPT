import torch
from torch import nn

from normalization import LayerNorm

torch.manual_seed(42)
x = torch.randn(2, 3, 4, requires_grad=True)

layer = LayerNorm(d_model=4)
reference = nn.LayerNorm(4, eps=layer.eps)

# 初始 gamma=1、beta=0 时，常量输入应输出全零。
constant = torch.ones(2, 3, 4)
torch.testing.assert_close(layer(constant), torch.zeros_like(constant))

with torch.no_grad():
    layer.gamma.copy_(torch.tensor([0.5, 1.0, 1.5, 2.0]))
    layer.beta.copy_(torch.tensor([-1.0, 0.0, 0.5, 1.0]))
    reference.weight.copy_(layer.gamma)
    reference.bias.copy_(layer.beta)
    expected = reference(x)

y = layer(x)
assert y.shape == x.shape
torch.testing.assert_close(y, expected)

y.square().mean().backward()
for grad in (x.grad, layer.gamma.grad, layer.beta.grad):
    assert grad is not None and torch.isfinite(grad).all()

print("LayerNorm 检查通过")