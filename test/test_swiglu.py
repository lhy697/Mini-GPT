import torch
from torch.nn import functional as F

from ffn import SwiGLU


torch.manual_seed(42)
x = torch.randn(2, 5, 8, requires_grad=True)
layer = SwiGLU(d_model=8, d_ff=24)
output = layer(x)

with torch.no_grad():
    gate = F.linear(x, layer.gate_proj.weight)
    features = F.linear(x, layer.up_proj.weight)
    expected = F.linear(F.silu(gate) * features, layer.down_proj.weight)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(layer(torch.zeros_like(x)), torch.zeros_like(x))

    # 改动一个 token，其他位置各自独立计算。
    changed = x.clone()
    changed[:, -1] += 5
    torch.testing.assert_close(layer(changed)[:, :-1], output[:, :-1])

assert output.shape == (2, 5, 8)
output.square().mean().backward()
assert x.grad is not None and torch.isfinite(x.grad).all()
for projection in (layer.gate_proj, layer.up_proj, layer.down_proj):
    assert projection.bias is None
    grad = projection.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert torch.count_nonzero(grad) > 0

print("SwiGLU 检查通过")
