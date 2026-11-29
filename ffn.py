#Attention 让一个 token 汇总其他位置的信息。FFN 接着对每个 token 自己的隐藏向量做非线性变换。所有位置共用同一组权重，每个位置独立计算。
import torch
from torch import nn

class FeedForward(nn.Module):
    #对每个 token 的隐藏向量独立做非线性变换。

    def __init__(self, d_model: int, d_ff: int) -> None:
        # 初始化父类，让 PyTorch 能注册下面的子层及其可训练参数。
        super().__init__()

        if d_model <= 0 or d_ff <= 0:
            raise ValueError("d_model and d_ff must be positive")

        # 第一层将每个 token 的特征从 C 维投影到 F 维。
        self.up_proj = nn.Linear(d_model, d_ff)

        # GELU 对每个中间特征单独计算，引入非线性。
        self.activation = nn.GELU()

        # 第二层将特征从 F 维投影回 C 维，方便后续与输入做残差相加。
        self.down_proj = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Linear 只变换最后一维，所有序列和位置共用同一组参数。
        hidden = self.up_proj(x)          # (B, T, C) → (B, T, F)

        # GELU 逐元素计算，张量形状不变。
        hidden = self.activation(hidden)  # (B, T, F) → (B, T, F)

        # 把每个 token 的向量投影回模型维度。
        return self.down_proj(hidden)     # (B, T, F) → (B, T, C)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        if d_model <= 0 or d_ff <= 0:
            raise ValueError("d_model and d_ff must be positive")

        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 两个分支各自把每个 token 从 C 维投影到 F 维。
        gate = self.gate_proj(x)  # (B, T, F)
        features = self.up_proj(x)  # (B, T, F)

        # 手写 SiLU(gate) = gate * sigmoid(gate)，再逐元素调节特征。
        activated_gate = gate * torch.sigmoid(gate)
        gated_features = activated_gate * features  # (B, T, F)
        return self.down_proj(gated_features)  # (B, T, C)
