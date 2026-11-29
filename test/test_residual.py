import torch

from ffn import FeedForward
from normalization import LayerNorm


torch.manual_seed(42)

norm = LayerNorm(d_model=8)
ffn = FeedForward(d_model=8, d_ff=32)
x = torch.randn(2, 3, 8, requires_grad=True)  # (B, T, C)

# 1. 归一化后交给 FFN，计算这个分支要加回输入的增量。
normalized = norm(x)       # (2, 3, 8)
update = ffn(normalized)   # (2, 3, 8)

# 2. 将增量加到原始输入上。两边形状相同，逐元素相加。
y = x + update
assert y.shape == x.shape

# 3. 把 FFN 最后一层的权重和偏置清零，让整个 FFN 输出为零。
with torch.no_grad():
    ffn.down_proj.weight.zero_()
    ffn.down_proj.bias.zero_()

# 参数改变后重新前向。这时只剩 x 直接相加的那条路径。
y = x + ffn(norm(x))
torch.testing.assert_close(y, x)

# y.sum() 对 y 的每个元素梯度都是 1，直接路径把它传给 x。
y.sum().backward()
torch.testing.assert_close(x.grad, torch.ones_like(x))

print("残差连接检查通过")