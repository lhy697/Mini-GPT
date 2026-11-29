import math

import torch

x = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])  # (B, T, C)
w_v = torch.tensor([[2.0, 0.0], [0.0, 4.0]])  # (C, C)

q = k = x                                     # W_Q 和 W_K 取单位矩阵
v = x @ w_v                                   # (B, T, C)

# 只交换 K 的最后两个轴，保留 batch 轴。
# (B, T, C) @ (B, C, T) -> (B, T, T)
scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))

# 最后一轴是 Key 位置，每个 Query 对所有 Key 的权重之和为 1。
weights = torch.softmax(scores, dim=-1)        # (B, T, T)
y = weights @ v                                # (B, T, C)

torch.testing.assert_close(weights.sum(dim=-1), torch.ones(1, 2))
print(y)