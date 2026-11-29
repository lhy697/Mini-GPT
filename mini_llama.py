import torch
from torch import nn

from attention import CausalSelfAttention
from embedding import TokenEmbedding
from ffn import SwiGLU
from kv_cache import KVCache
from normalization import RMSNorm


class MiniLLaMABlock(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, dropout: float, n_kv_heads: int | None = None
    ) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads, dropout, use_rope=True, n_kv_heads=n_kv_heads)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        cache: KVCache | None = None,
        layer_index: int = 0,
    ) -> torch.Tensor:
        # 两条残差分支都保持 (B, T, C)，归一化在子层之前完成。
        h = x + self.attention(
            self.attention_norm(x), position_ids=position_ids, cache=cache, layer_index=layer_index
        )
        return h + self.ffn(self.ffn_norm(h))


class MiniLLaMA(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        dropout: float = 0.0,
        n_kv_heads: int | None = None,
    ) -> None:
        super().__init__()
        if block_size <= 0 or n_layers <= 0:
            raise ValueError("block_size and n_layers must be positive")

        self.block_size = block_size
        self.token_embedding = TokenEmbedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            MiniLLaMABlock(d_model, n_heads, d_ff, dropout, n_kv_heads) for _ in range(n_layers)
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def new_cache(
        self, batch_size: int, *, mode: str = "dynamic", capacity: int | None = None,
        storage_dtype: torch.dtype | None = None,
    ) -> KVCache:
        """为单个推理请求创建空缓存。"""
        capacity = self.block_size if capacity is None else capacity
        if not 1 <= capacity <= self.block_size:
            raise ValueError(f"cache capacity must be in [1, {self.block_size}]")
        attention = self.blocks[0].attention
        weight = attention.k_proj.weight
        return KVCache(
            mode=mode,
            n_layers=len(self.blocks),
            batch_size=batch_size,
            capacity=capacity,
            n_heads=attention.n_kv_heads,
            head_dim=attention.head_dim,
            device=weight.device,
            dtype=weight.dtype,
            storage_dtype=storage_dtype,
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        cache: KVCache | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, KVCache]:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (B, T)")
        seq_len = token_ids.size(1)
        if not 1 <= seq_len <= self.block_size:
            raise ValueError(f"sequence length must be in [1, {self.block_size}]")

        x = self.token_embedding(token_ids)  # (B, T) → (B, T, C)
        if cache is None:
            if position_ids is None:
                position_ids = torch.arange(seq_len, device=x.device)
            return self._forward_blocks(x, position_ids)

        if self.training or torch.is_grad_enabled():
            raise ValueError("KV cache requires eval() and disabled gradients")
        if cache.batch_size != token_ids.size(0):
            raise ValueError("input batch size must match the KV cache")
        end = cache.length + seq_len
        if end > self.block_size:
            raise ValueError(f"KV cache capacity {self.block_size}, requested length {end}")
        cache_positions = torch.arange(cache.length, end, device=x.device)
        if position_ids is not None and (
            position_ids.dtype != torch.long
            or not torch.equal(position_ids.to(x.device), cache_positions)
        ):
            raise ValueError("position_ids must continue from the KV cache length")

        with cache.write_step(seq_len):
            logits = self._forward_blocks(x, cache_positions, cache)
        return logits, cache

    def _forward_blocks(
        self, x: torch.Tensor, position_ids: torch.Tensor, cache: KVCache | None = None
    ) -> torch.Tensor:
        # 每个 Block 都使用同一组位置 ID，在 Attention 内旋转 Q 和 K。
        for layer_index, block in enumerate(self.blocks):
            x = block(x, position_ids=position_ids, cache=cache, layer_index=layer_index)
        return self.lm_head(self.final_norm(x))  # (B, T, C) → (B, T, V)
