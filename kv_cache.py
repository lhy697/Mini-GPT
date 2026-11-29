from collections.abc import Iterator
from contextlib import contextmanager

import torch


class KVCache:
    """一个请求的逐层 K/V，张量布局为 (B, H, S, D)。"""

    def __init__(
        self,
        *,
        mode: str,
        n_layers: int,
        batch_size: int,
        capacity: int,
        n_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        storage_dtype: torch.dtype | None = None,
    ) -> None:
        if mode not in ("dynamic", "preallocated"):
            raise ValueError("cache mode must be dynamic or preallocated")
        if min(n_layers, batch_size, capacity, n_heads, head_dim) <= 0:
            raise ValueError("cache dimensions and capacity must be positive")

        self.mode = mode
        self.batch_size = batch_size
        self.capacity = capacity
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.storage_dtype = dtype if storage_dtype is None else storage_dtype
        if not self.storage_dtype.is_floating_point:
            raise ValueError("KV storage dtype must be floating-point")
        self._length = 0
        self._write_end: int | None = None
        self._bytes_per_position = 2 * n_layers * batch_size * n_heads * head_dim * self.storage_dtype.itemsize
        self._layers: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_layers

        if mode == "preallocated":
            shape = (batch_size, n_heads, capacity, head_dim)
            # 常规 Tensor 可在 no_grad 和 inference_mode 两种推理上下文中写入。
            with torch.inference_mode(False):
                self._layers = [
                    (torch.empty(shape, device=device, dtype=self.storage_dtype),
                     torch.empty(shape, device=device, dtype=self.storage_dtype))
                    for _ in range(n_layers)
                ]

    @property
    def length(self) -> int:
        return self._length

    @property
    def used_bytes(self) -> int:
        """当前有效 K/V 数据占用的字节数。"""
        return self.length * self._bytes_per_position

    @property
    def allocated_bytes(self) -> int:
        """持久 K/V 张量的容量，按张量字节数计。"""
        positions = self.capacity if self.mode == "preallocated" else self.length
        return positions * self._bytes_per_position

    def layer_tensors(self, layer_index: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """读取指定层已提交的有效区间。"""
        layer = self._layers[layer_index]
        if layer is None or self.length == 0:
            return None
        keys, values = layer
        return keys[:, :, :self.length, :], values[:, :, :self.length, :]

    def reset(self) -> None:
        if self._write_end is not None:
            raise RuntimeError("Cannot reset an active KV cache")
        self._length = 0
        if self.mode == "dynamic":
            self._layers = [None] * len(self._layers)

    @contextmanager
    def write_step(self, num_tokens: int) -> Iterator[None]:
        if self._write_end is not None:
            raise RuntimeError("KV cache already has an active forward pass")
        end = self.length + num_tokens
        if num_tokens <= 0 or end > self.capacity:
            raise ValueError(f"KV cache capacity {self.capacity}, requested length {end}")

        previous_layers = self._layers.copy()
        self._write_end = end
        try:
            yield
        except BaseException:
            self._layers = previous_layers
            raise
        else:
            self._length = end
        finally:
            self._write_end = None

    def append_layer(
        self, layer_index: int, keys: torch.Tensor, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        end = self._write_end
        if end is None:
            raise RuntimeError("KV cache append requires an active forward pass")
        start = self.length
        expected_shape = (self.batch_size, self.n_heads, end - start, self.head_dim)
        for tensor in (keys, values):
            if tensor.shape != expected_shape or tensor.device != self.device or tensor.dtype != self.dtype:
                raise ValueError("K/V shape, device or dtype does not match the KV cache")

        if self.mode == "dynamic":
            keys, values = keys.to(self.storage_dtype), values.to(self.storage_dtype)
            previous = self._layers[layer_index]
            if previous is not None:
                keys = torch.cat((previous[0], keys), dim=2)
                values = torch.cat((previous[1], values), dim=2)
            self._layers[layer_index] = (keys, values)
            return keys.to(self.dtype), values.to(self.dtype)

        storage = self._layers[layer_index]
        assert storage is not None
        key_storage, value_storage = storage
        key_storage[:, :, start:end, :].copy_(keys)
        value_storage[:, :, start:end, :].copy_(values)
        return key_storage[:, :, :end, :].to(self.dtype), value_storage[:, :, :end, :].to(self.dtype)
