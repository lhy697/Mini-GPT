import torch
from torch import nn

# 把每个 token 的特征向量先减去自己的均值，再除以自己的标准差（计算时加上 eps 防止除零）
# 最后用可训练的 gamma 和 beta 做缩放和平移。
# 输入和输出都是 (B, T, C)，每个 token 各自计算均值和方差。
class LayerNorm(nn.Module):
    #创建 LayerNorm 层，保存 eps，初始化缩放参数 gamma 和平移参数 beta。
    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        #初始化父类 nn.Module，让 PyTorch 能登记和管理这一层的参数。
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive")

        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))   # (C,)
        self.beta = nn.Parameter(torch.zeros(d_model))   # (C,)

    #在调用 layer(x) 时执行，检查输入的特征数并计算 LayerNorm 输出。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0 or x.size(-1) != self.gamma.numel():
            raise ValueError("x must have d_model features in its last dimension")

        # 对每个 token 的 C 个特征求均值和总体方差。
        # (B, T, C) → (B, T, 1)
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, correction=0)

        # (B, T, 1) 沿最后一维广播，结果仍是 (B, T, C)。
        normalized = (x - mean) / torch.sqrt(variance + self.eps)

        # (C,) 沿 B 和 T 广播，各 token 共享同一组仿射参数。
        return normalized * self.gamma + self.beta


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive")

        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0 or x.size(-1) != self.gamma.numel():
            raise ValueError("x must have d_model features in its last dimension")

        # 每个 token 沿特征维求均方，(B, T, C) → (B, T, 1)。
        mean_square = x.square().mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(mean_square + self.eps) * self.gamma
