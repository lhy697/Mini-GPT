import torch
from torch import nn

from block import TransformerBlock
from embedding import PositionEmbedding, TokenEmbedding
from normalization import LayerNorm


class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.position_embedding = PositionEmbedding(block_size, d_model)

        self.blocks = nn.ModuleList(
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        )
        self.final_norm = LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        token_vectors = self.token_embedding(token_ids)                # (B, T, C)
        position_vectors = self.position_embedding(token_ids.size(1))  # (T, C)
        x = token_vectors + position_vectors                           # (B, T, C)

        for block in self.blocks:
            x = block(x)  # (B, T, C)

        x = self.final_norm(x)  # (B, T, C)
        return self.lm_head(x)  # (B, T, V)