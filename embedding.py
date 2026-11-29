import torch
from torch import nn

#创建 TokenEmbedding(vocab_size, d_model) 时,定义 token 嵌入层。词表中的每个 token 都有一个可训练的向量。
class TokenEmbedding(nn.Module):
    #检查参数，创建形状为 (vocab_size, d_model) 的权重表 self.weight。第 i 行对应 token ID i。
    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        # 1. 初始化权重表，形状为 (V, C)。
        if vocab_size <= 0 or d_model <= 0:
            raise ValueError("vocab_size and d_model must be positive")

        self.weight = nn.Parameter(torch.randn(vocab_size, d_model))

    # token_embedding(token_ids) 时,检查输入形状、类型和 ID 范围，然后用 self.weight[token_ids] 批量查表。输入 (B, T)，输出 (B, T, C)。
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # 2. 检查输入形状、类型和 ID 范围。
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (B, T)")

        if token_ids.dtype != torch.long:
            raise TypeError("token_ids must have dtype torch.long")

        vocab_size = self.weight.shape[0]
        invalid_ids = (token_ids < 0) | (token_ids >= vocab_size)
        if invalid_ids.any():
            raise IndexError(f"token IDs must be in [0, {vocab_size})")

        # 3. 批量查表，每个 ID 对应一个 C 维向量。
        return self.weight[token_ids]
    
#创建 PositionEmbedding(block_size, d_model) 时,定义可学习的绝对位置嵌入层。每个位置都有一个可训练的向量。
class PositionEmbedding(nn.Module):
    #检查参数，创建形状为 (block_size, d_model) 的权重表 self.weight。第 t 行对应位置 t，`block_size` 是支持的最大序列长度。
    def __init__(self, block_size: int, d_model: int) :
        super().__init__()
        if block_size <= 0 or d_model <= 0:
            raise ValueError("block_size and d_model must be positive")

        # (block_size, C)。第 t 行是位置 t 的可训练向量。
        self.weight= nn.Parameter(torch.randn(block_size, d_model))
    
    #检查序列长度，生成位置编号 0 到 seq_len - 1，查出对应向量。输入是整数 T，输出是 (T, C)。
    def forward(self, seq_len: int) -> torch.Tensor:
        block_size = self.weight.shape[0]
        if seq_len < 0 or seq_len > block_size:
            raise ValueError(f"seq_len must be in [0, {block_size}]")
        # 从权重读取 device，让索引和权重一起适配 CPU 或 CUDA。
        position_ids = torch.arange(
            seq_len, dtype=torch.long, device=self.weight.device
        )

        # 每个位置编号查出一个 C 维向量，得到 (T, C)。
        return self.weight[position_ids]
