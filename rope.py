import math

import torch


ROPE_BASE = 10_000.0


def apply_rope(
    x: torch.Tensor, position_ids: torch.Tensor, base: float = ROPE_BASE
) -> torch.Tensor:
    """按相邻坐标配对旋转 (B, H, T, D) 张量，所有批次和头共享位置 ID。"""
    if x.ndim != 4 or not x.is_floating_point():
        raise ValueError("x must be a floating-point tensor with shape (B, H, T, D)")

    seq_len, head_dim = x.shape[-2:]
    if head_dim == 0 or head_dim % 2 != 0:
        raise ValueError("head_dim must be positive and even")
    if position_ids.shape != (seq_len,) or position_ids.dtype != torch.long:
        raise ValueError("position_ids must have shape (T,) and dtype torch.long")
    if not math.isfinite(base) or base <= 0:
        raise ValueError("base must be finite and positive")

    # 半精度输入至少使用 float32 计算角度和旋转结果。
    angle_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    pair_dimensions = torch.arange(0, head_dim, 2, device=x.device, dtype=angle_dtype)
    frequencies = base ** (-pair_dimensions / head_dim)  # (D/2,)
    positions = position_ids.to(device=x.device, dtype=angle_dtype)
    angles = positions[:, None] * frequencies  # (T, D/2)，沿 B、H 两维广播
    cos, sin = angles.cos(), angles.sin()

    # 偶数列和奇数列形成 D/2 对相邻坐标，各自形状为 (B, H, T, D/2)。
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated_even = even * cos - odd * sin
    rotated_odd = even * sin + odd * cos

    # 先把每对坐标放回一起，再合并最后两维，恢复相邻坐标的顺序。
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2).to(x.dtype)
