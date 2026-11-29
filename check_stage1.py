import torch

from embedding import PositionEmbedding, TokenEmbedding
from model import MiniGPT

model = MiniGPT(
    vocab_size=5, block_size=4, d_model=2,
    n_heads=1, d_ff=8, n_layers=1,
).cpu()

# 按类型找到模型里的两张表，兼容不同的成员变量名。
token_embedding = next(m for m in model.modules() if isinstance(m, TokenEmbedding))
position_embedding = next(m for m in model.modules() if isinstance(m, PositionEmbedding))

# 固定权重，方便手算。no_grad 只用于写入这两张表。
with torch.no_grad():
    token_embedding.weight.copy_(
        torch.arange(10, dtype=torch.float32).reshape(5, 2)
    )
    position_embedding.weight.copy_(
        torch.tensor([[0., 0.], [10., 20.], [30., 40.], [50., 60.]])
    )

# B=2，T=3，C=2。token 1 出现了三次。
token_ids = torch.tensor([[1, 2, 1], [3, 0, 1]], dtype=torch.long)
x = token_embedding(token_ids) + position_embedding(token_ids.size(1))

# 前向：检查设备、形状和每个位置的具体数值。
assert x.device.type == "cpu"
assert x.shape == (2, 3, 2)
expected = torch.tensor([
    [[2., 3.], [14., 25.], [32., 43.]],
    [[6., 7.], [10., 21.], [32., 43.]],
])
torch.testing.assert_close(x, expected)
print("前向通过，输出形状为", tuple(x.shape))

# 反向：每个输出分量的梯度都是 1。
x.sum().backward()
torch.testing.assert_close(
    token_embedding.weight.grad,
    torch.tensor([[1., 1.], [3., 3.], [1., 1.], [1., 1.], [0., 0.]]),
)
torch.testing.assert_close(
    position_embedding.weight.grad,
    torch.tensor([[2., 2.], [2., 2.], [2., 2.], [0., 0.]]),
)
print("反向通过，两张表的梯度正确")

# 边界：最多支持 4 个位置，长度 5 应抛出 ValueError。
try:
    model(torch.zeros((1, 5), dtype=torch.long))
except ValueError:
    print("长度检查通过")
else:
    raise AssertionError("长度超过 block_size 时应抛出 ValueError")