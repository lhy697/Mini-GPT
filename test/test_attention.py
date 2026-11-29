import torch

from attention import SingleHeadSelfAttention

attention = SingleHeadSelfAttention(d_model=2)
with torch.no_grad():
    attention.q_proj.weight.copy_(torch.eye(2))
    attention.k_proj.weight.copy_(torch.eye(2))
    attention.v_proj.weight.copy_(torch.diag(torch.tensor([2.0, 4.0])))

x = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
output = attention(x)

# 位置 0 只能访问自己的 Value，位置 1 可以访问两个位置。
expected = torch.tensor([[[2.0, 0.0], [0.6605, 2.6790]]])
# 手算参考值保留了四位小数，用绝对误差比较。
torch.testing.assert_close(output, expected, atol=1e-4, rtol=0)

output.square().sum().backward()
for projection in (attention.q_proj, attention.k_proj, attention.v_proj):
    grad = projection.weight.grad
    assert grad is not None and torch.isfinite(grad).all()

print("Attention 测试通过")
