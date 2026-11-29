# 第十阶段 · Mini LLaMA 的 KV Cache

第十阶段在 Mini LLaMA 上实现了动态追加和预分配两种 KV Cache。两种实现都支持 Prefill、单 token Decode 和分块 Prefill，并通过了与完整前向的 logits 对照。命令行入口可以切换三种生成方式，便于复现同一请求。

## 10.1 · 重复计算从哪里来

原有的 `generate()` 每轮把当前窗口重新送进模型，取 `logits[:, -1, :]` 预测下一个 token。例如输入 `red` 时，第一轮处理 `red`，预测 `e`。第二轮处理 `rede`，预测 `a`。第二轮的三组历史 K、V 已经在第一轮算过一次。

因果 Attention 使历史位置只依赖当前位置及其左侧的 token。前缀内容和位置保持一致时，追加一个 token 后，历史位置的各层 K、V 仍可复用。逐 token Decode 只需要新位置的 Q 来查询历史和当前 K，再加权求和所有可见的 V。

| 操作 | 模型输入 | 每层缓存如何变化 |
|---|---|---|
| **Prefill** | 整段 prompt，例如 `red` | 保存 3 个位置的 K、V，并得到预测首个新 token 的 logits。 |
| **Decode** | 上一步生成的 token，例如 `e` | 新增 1 个位置的 K、V，用新 Q 查询全部 4 个位置。 |
| **分块 Prefill** | 一段连续的新 token | 一次追加多个位置。块内每个 Query 可访问全部历史和块内截至自己的位置。 |

每层各存一份 K 和 V。K 在 RoPE 旋转之后入缓存，V 在线性投影和拆头之后入缓存。这样后续每层直接读到计算注意力所需的历史张量。

## 10.2 · 接口、张量与因果掩码

| 文件 | 负责的工作 |
|---|---|
| `kv_cache.py` | 管理每层的 K、V，支持动态追加、固定容量写入、长度提交、重置和字节统计。 |
| `mini_llama.py` | `new_cache()` 按模型配置创建缓存。前向把同一请求的缓存和绝对位置 ID 传到各层。 |
| `attention.py` | 投影新 token 的 Q、K、V，对新 Q、K 施加 RoPE，追加缓存后计算带历史偏移的 Attention。 |
| `inference.py` | 生成入口创建每个请求的缓存，首轮送整段 prompt，后续只送最新生成的 token。 |
| `test/test_kv_cache.py` | 对照完整前向，覆盖逐 token、Prefill 后 Decode、分块 Prefill、容量、重置和写入回滚。 |

设 batch 大小为 $B$，头数为 $H$，每头维度为 $D$，旧缓存长度为 $S$，本次输入长度为 $T_{\mathrm{new}}$，词表大小为 $V$。

| 张量 | 形状 |
|---|---|
| 本次输入 token ID | `(B, T_new)` |
| 本层新增 Q、K、V | `(B, H, T_new, D)` |
| 本层追加后的 K、V | `(B, H, S + T_new, D)` |
| Attention 分数 | `(B, H, T_new, S + T_new)` |
| 本次输出 logits | `(B, T_new, V)` |

新 token 的 RoPE 位置从 $S$ 开始。对块内第 $i$ 个 Query，可访问的 Key 满足 $j \le S+i$。代码使用 `tril(diagonal=past_length)` 实现这一偏移。

例如 $S=3$、$T_{\mathrm{new}}=2$ 时，两个 Query 的绝对位置是 3 和 4。掩码中的 `1` 表示允许访问。

| Query 的位置 | Key 0 | Key 1 | Key 2 | Key 3 | Key 4 |
|---:|---:|---:|---:|---:|---:|
| 3 | 1 | 1 | 1 | 1 | 0 |
| 4 | 1 | 1 | 1 | 1 | 1 |

## 10.3 · 两种缓存的状态管理

| 模式 | 写入方式 | 重置后的状态 |
|---|---|---|
| `dynamic` | 第一次保存新 K/V，后续沿序列维用 `torch.cat` 追加。 | 有效长度归零，释放缓存对象持有的 K/V 张量。 |
| `preallocated` | 每层预先分配两个 `(B,H,capacity,D)` 张量，原地写入增量，Attention 读取有效切片。 | 有效长度归零，预分配空间可供下一次请求复用。 |

- 缓存前向要求 `model.eval()` 和禁用梯度，例如用 `torch.inference_mode()`。创建缓存时根据模型权重选择 device 和 dtype。
- 一个缓存对应一个请求。命令行在生成入口为每个请求创建缓存。手动复用时，先调用 `cache.reset()`。
- 当前实现采用固定 batch、等长输入、连续位置和固定上限。显式传入 `position_ids` 时，要从当前缓存长度连续编号。写入超出容量会报错。
- 一次调用中，各层都按同一个旧长度写入。整次前向成功后才提交新长度。若中途失败，动态缓存恢复先前的张量引用，预分配缓存继续以旧长度为有效边界。重试时会覆盖此次未提交的尾部。
- Python 的无缓存调用 `model(ids)` 返回 logits。缓存调用 `model(ids, cache=cache)` 返回 `(logits, cache)`，返回的 cache 是原请求对象。

### Python 中验证 Prefill 和 Decode

在项目根目录运行。样例先处理 `red`，再送入 `e`，最后把两段 logits 拼起来，与一次性输入 `rede` 的结果对照。

```python
import torch

from mini_llama import MiniLLaMA
from tokenizer import encode

saved = torch.load(
    "checkpoints/mini-llama-v1.pt", map_location="cpu", weights_only=True
)
model = MiniLLaMA(**saved["model_config"]).eval()
model.load_state_dict(saved["model_state"])
ids = torch.tensor([encode("rede")])

with torch.inference_mode():
    cache = model.new_cache(batch_size=1, mode="preallocated")
    prefill_logits, cache = model(ids[:, :3], cache=cache)
    print(cache.length, cache.used_bytes, cache.allocated_bytes)  # 3 384 512

    decode_logits, cache = model(ids[:, 3:], cache=cache)
    print(cache.length, cache.used_bytes, cache.allocated_bytes)  # 4 512 512

    combined = torch.cat((prefill_logits, decode_logits), dim=1)
    torch.testing.assert_close(combined, model(ids), atol=1e-5, rtol=1e-4)
```

## 10.4 · 内存与计算量

普通 MHA 的有效缓存字节数为

$$
M_{KV}=2 \times L \times B \times S \times H_{KV} \times D \times \operatorname{bytes}(\mathrm{dtype})
$$

前面的 $2$ 来自 K 和 V，$L$ 是层数，普通 MHA 中 $H_{KV}=H$。动态缓存按 $S$ 计有效和已分配字节数。预分配缓存仍按 $S$ 计有效字节数，按 `capacity` 计分配字节数。两项都只统计持久 K/V 张量。

当前 Checkpoint 使用两层、两头、每头 4 维，FP32 每个元素占 4 字节。以 $B=1$、容量为 4 为例，每新增一个位置，各层合计增加 128 B。

| 有效缓存长度 | 两种模式的有效数据 | 动态缓存分配 | 预分配缓存分配 |
|---:|---:|---:|---:|
| 3 | 384 B | 384 B | 512 B |
| 4 | 512 B | 512 B | 512 B |

单层 Attention 全量计算长度为 $S$ 的前缀，计算量约为 $O(S^2C)$。带缓存的单 token Decode 用一个新 Query 匹配长度约为 $S$ 的 Key，约为 $O(SC)$，其中 $C=H\times D$。动态追加还会复制历史缓存，预分配只把新增片段写入保留的空间。端到端延迟、吞吐和显存峰值在第十一阶段测量。

## 验收结果与复现

CPU 环境使用 PyTorch `2.14.1+cpu`。项目的 13 个测试模块和 `check_stage1.py` 均通过。

| 验收项 | 结果 |
|---|---|
| 逐 token、Prefill 后 Decode、分块 Prefill | 两种模式均与完整前向对齐，测试容差为 `atol=1e-5`、`rtol=1e-4`。 |
| 双缓存对齐 | `mini-llama-v1.pt` 的 `red` Prefill 加 `e` Decode 中，两种模式与完整前向的 logits 最大绝对误差均为约 `7.15e-7`。 |
| 贪心生成 | Prompt 为 `re`、生成 2 个新 token 时，三种方式均输出 `reee`。投影跟踪中，每层重新计算的 K 位置从 `2 + 3` 减到 `2 + 1`。 |
| 预分配、重置与容量 | 写入过程中预分配存储地址保持固定。重置后的新请求与独立前向一致，容量越界被拒绝。 |
| 中断后重试 | 在第一层写完、第二层开始前模拟失败。旧长度和有效前缀仍可用，重试的 logits 与完整前向一致。 |
| 旧模型回归 | 原版 Mini GPT 的 Checkpoint 仍可用默认方式生成。 |

### PowerShell 命令

在项目根目录运行测试和生成对照。

```powershell
.\.venv\Scripts\python.exe -B -m test.test_kv_cache
.\.venv\Scripts\python.exe .\inference.py --checkpoint .\checkpoints\mini-llama-v1.pt --prompt "re" --max-new-tokens 2 --temperature 0 --kv-cache none
.\.venv\Scripts\python.exe .\inference.py --checkpoint .\checkpoints\mini-llama-v1.pt --prompt "re" --max-new-tokens 2 --temperature 0 --kv-cache dynamic
.\.venv\Scripts\python.exe .\inference.py --checkpoint .\checkpoints\mini-llama-v1.pt --prompt "re" --max-new-tokens 2 --temperature 0 --kv-cache preallocated
```

当前 Checkpoint 的 `block_size=4`。开启缓存时，prompt 的 **token 数**加上 `--max-new-tokens` 最多为 4。例如 ASCII 文本 `re` 含 2 个 token，可再生成 2 个。较长的等价性测试用 `block_size=8` 的模型覆盖分块和多步 Decode。
