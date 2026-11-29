import math

import torch
from torch import nn

from kv_cache import KVCache
from rope import apply_rope


class SingleHeadSelfAttention(nn.Module):
    #创建 q_proj、`k_proj`、`v_proj` 三个线性层，每个都把 C 维向量映射到 C 维。
    def __init__(self, d_model: int) -> None:
        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model must be positive")

        # 三组独立的可训练投影，每组都把 C 维向量映射到 C 维。
        # 关闭偏置，方便复现上一节的手算结果。
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

    #用一个头计算因果注意力。每个位置根据注意力权重，汇总自己和之前位置的 Value。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.size(-1) != self.q_proj.in_features:
            raise ValueError("x must have shape (B, T, d_model)")

        # 1. 同一份输入经过三组投影，Q、K、V 都是 (B, T, C)。
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. 交换 K 的最后两个轴，保留 batch 轴。
        # (B, T, C) @ (B, C, T) -> (B, T, T)
        # scores[b, i, j] 是第 i 个 Query 与第 j 个 Key 的缩放点积。
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))

        seq_len = x.size(1)

        # (T, T)。True 表示允许访问，包含对角线。
        allowed = torch.ones(
            (seq_len, seq_len), dtype=torch.bool, device=scores.device
        ).tril()

        # scores 是 (B, T, T)，同一个 mask 沿 batch 轴广播。
        # ~allowed 把未来位置标为 True，masked_fill 将这些分数设为负无穷。
        scores = scores.masked_fill(~allowed, float("-inf"))

        # 3. 沿 Key 位置做 Softmax。每个 Query 分到的权重之和为 1。
        weights = torch.softmax(scores, dim=-1)

        # 4. 用权重对各位置的 Value 加权求和。
        # (B, T, T) @ (B, T, C) -> (B, T, C)
        return weights @ v


class CausalSelfAttention(nn.Module):
    #检查 d_model 能否被 n_heads 整除，算出每个头的维度，然后创建 Q、K、V 投影和 out_proj
    def __init__(
        self, d_model: int, n_heads: int, dropout: float = 0.0, *,
        use_rope: bool = False, n_kv_heads: int | None = None,
    ) -> None:
        super().__init__()

        if d_model <= 0 or n_heads <= 0:
            raise ValueError("d_model and n_heads must be positive")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        if self.n_kv_heads <= 0 or n_heads % self.n_kv_heads != 0:
            raise ValueError("n_kv_heads must be a positive divisor of n_heads")
        self.head_dim = d_model // n_heads
        if use_rope and self.head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim")
        self.use_rope = use_rope

        # Q 为每个查询头生成特征，K/V 可由多个查询头共享。
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        kv_dim = self.n_kv_heads * self.head_dim
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)

        # 合并各头后，用线性层混合不同头的信息。
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(p=dropout)

    #把 Q、K、V 拆成多个头，各头独立计算因果注意力，再拼回去，由 out_proj 混合各头的信息。
    def forward(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
        cache: KVCache | None = None,
        layer_index: int = 0,
    ) -> torch.Tensor:
        if x.ndim != 3 or x.size(-1) != self.q_proj.in_features:
            raise ValueError("x must have shape (B, T, d_model)")
        if position_ids is not None and not self.use_rope:
            raise ValueError("position_ids requires use_rope=True")

        batch_size, seq_len, d_model = x.shape
        past_length = 0 if cache is None else cache.length
        head_shape = (batch_size, seq_len, self.n_heads, self.head_dim)
        kv_shape = (batch_size, seq_len, self.n_kv_heads, self.head_dim)

        # 投影得到 (B, T, C)，把 C 拆成 H × D，再交换 T 和 H。
        # (B, T, C) → (B, T, H, D) → (B, H, T, D)
        q = self.q_proj(x).reshape(head_shape).transpose(1, 2)
        k = self.k_proj(x).reshape(kv_shape).transpose(1, 2)
        v = self.v_proj(x).reshape(kv_shape).transpose(1, 2)

        if self.use_rope:
            if position_ids is None:
                position_ids = torch.arange(past_length, past_length + seq_len, device=q.device)
            # 每个位置旋转 Q 和 K，保持各自的头数。
            q = apply_rope(q, position_ids)
            k = apply_rope(k, position_ids)

        if cache is not None:
            # 缓存旋转后的 K 和投影后的 V，只为新输入计算 Q/K/V。
            k, v = cache.append_layer(layer_index, k, v)

        if self.n_kv_heads != self.n_heads:
            # 缓存存 H_kv 个头，计算点积时才按查询头分组展开。
            repeats = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        # 每个 batch 的每个头独立计算注意力分数。
        # (B, H, T, D) @ (B, H, D, S+T) → (B, H, T, S+T)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 新 Query i 可以访问全部历史位置和新位置 0..i。
        # (T, S+T) 的 Mask 自动沿 B 和 H 两个轴广播。
        allowed = torch.ones(
            (seq_len, k.size(2)), dtype=torch.bool, device=scores.device
        ).tril(diagonal=past_length)
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # (B, H, T, S+T)
        weights = self.attn_dropout(weights)
        head_outputs = weights @ v             # (B, H, T, D)

        # 先换回 (B, T, H, D)，再按每个 token 合并 H 和 D。
        # contiguous() 让转置后的张量可以用 view 合并这两个轴。
        merged = head_outputs.transpose(1, 2).contiguous()
        merged = merged.view(batch_size, seq_len, d_model)

        return self.out_proj(merged)  # (B, T, C)
