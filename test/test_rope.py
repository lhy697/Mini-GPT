import math

import torch

from attention import CausalSelfAttention
from rope import apply_rope


# 位置 1、D=4 时，两对坐标分别旋转 1 和 0.01 弧度。
pairs = torch.tensor([[[[1.0, 0.0, 1.0, 0.0]]]])
expected = torch.tensor([[[[math.cos(1), math.sin(1), math.cos(0.01), math.sin(0.01)]]]])
torch.testing.assert_close(apply_rope(pairs, torch.tensor([1])), expected)

torch.manual_seed(42)
# 模拟 Attention 拆头并转置后的 Q 和 K，(B, H, T, D) = (2, 2, 5, 4)。
q = torch.randn(2, 5, 2, 4).transpose(1, 2).requires_grad_()
k = torch.randn_like(q)
positions = torch.arange(5)
rotated_q = apply_rope(q, positions)
rotated_k = apply_rope(k, positions)

assert rotated_q.shape == q.shape
torch.testing.assert_close(rotated_q[:, :, 0, :], q[:, :, 0, :], rtol=0, atol=0)
torch.testing.assert_close(
    torch.linalg.vector_norm(rotated_q, dim=-1),
    torch.linalg.vector_norm(q, dim=-1),
)

# Q 和 K 的所有位置同时向后移 7，任意一对位置的距离保持相同。
scores = rotated_q @ rotated_k.transpose(-2, -1)
shifted_q = apply_rope(q, positions + 7)
shifted_k = apply_rope(k, positions + 7)
shifted_scores = shifted_q @ shifted_k.transpose(-2, -1)
torch.testing.assert_close(scores, shifted_scores)

scores.square().mean().backward()
assert q.grad is not None and torch.isfinite(q.grad).all()

print("RoPE 检查通过")

# 让位置间距不均匀，确保 Attention 使用了传入的 ID。
x = torch.randn(2, 5, 8, requires_grad=True)
attention = CausalSelfAttention(8, 2, use_rope=True).eval()
position_ids = torch.tensor([3, 5, 6, 9, 10])
output = attention(x, position_ids=position_ids)
assert output.shape == x.shape

with torch.no_grad():
    q = attention.q_proj(x).reshape(2, 5, 2, 4).transpose(1, 2)
    k = attention.k_proj(x).reshape(2, 5, 2, 4).transpose(1, 2)
    v = attention.v_proj(x).reshape(2, 5, 2, 4).transpose(1, 2)
    scores = apply_rope(q, position_ids) @ apply_rope(k, position_ids).transpose(-2, -1)
    causal_mask = torch.ones(5, 5, dtype=torch.bool).triu(diagonal=1)
    weights = (scores / math.sqrt(4)).masked_fill(causal_mask, float("-inf")).softmax(dim=-1)
    expected = attention.out_proj((weights @ v).transpose(1, 2).reshape(2, 5, 8))
    torch.testing.assert_close(output, expected)

    changed = x.clone()
    changed[:, 3:] += 5
    torch.testing.assert_close(output[:, :3], attention(changed, position_ids=position_ids)[:, :3])
    torch.testing.assert_close(attention(x), attention(x, position_ids=torch.arange(5) + 7))

output.square().mean().backward()
for parameter in attention.parameters():
    assert parameter.grad is not None and torch.isfinite(parameter.grad).all()

print("RoPE Attention 检查通过")
