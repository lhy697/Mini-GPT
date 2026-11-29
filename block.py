import torch
from torch import nn

from attention import CausalSelfAttention
from ffn import FeedForward
from normalization import LayerNorm


class TransformerBlock(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads, dropout)
        self.norm2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Attention 汇总当前及历史位置的信息，增量加回 x。
        h = x + self.attention(self.norm1(x))  # (B, T, C)

        # FFN 逐位置处理更新后的 h，增量加回 h。
        return h + self.ffn(self.norm2(h))     # (B, T, C)