# Mini GPT 从零实现 · 阶段 1–11 总结

项目从单个 Transformer 运算开始，完成了使用绝对位置 Embedding 的 Mini GPT，以及使用 RoPE、RMSNorm、SwiGLU 和 KV Cache 的 Mini LLaMA。两个模型均可训练和推理。最后以相同权重比较三种推理路径，再由独立的 C 前向程序逐层对齐 PyTorch。

实验环境为 Windows 11、Python 3.14.2、PyTorch 2.14.1+cpu。第十一阶段的性能数据来自 Intel Core Ultra 7 255H 的单线程 CPU，使用 FP32 模型计算。

## 各阶段的实现与验收

| 阶段 | 实现内容 | 验收或产出 |
|---|---|---|
| **1 Embedding 与位置编码** | `embedding.py` 根据 ID 查 Token Embedding，原版模型再加可学习的绝对位置 Embedding。 | 检查查表值、重复 ID 的梯度累加和序列长度边界。 |
| **2 单头 Self-Attention** | `attention.py` 独立实现 Q、K、V 投影、缩放点积、Softmax 与 Value 聚合。 | 用手算例子校验权重和与输出，检查投影梯度。 |
| **3 Causal Mask 与多头 Attention** | 将 `(B,T,C)` 拆成 `(B,H,T,D)`，按头生成注意力分数。屏蔽未来位置，合并各头并做输出投影。 | 检查模型的因果性、多头输出和 Attention Dropout。 |
| **4 LayerNorm、FFN 与残差** | `normalization.py` 实现 LayerNorm，`ffn.py` 实现逐 token 的 GELU FFN，两条残差路径连接子层。 | LayerNorm 与官方实现对齐。将变换分支置零时，残差输出等于输入，输入梯度全为 1。 |
| **5 Transformer Block 与模型** | `block.py` 组装 Pre-Norm Block，`model.py` 堆叠 Block 并接最终 LayerNorm 和 LM Head。 | 完整前向输出 `(B,T,V)`，通过因果性、交叉熵反传和权重重载检查。 |
| **6 Tokenizer、Dataset 与 DataLoader** | `tokenizer.py` 以 UTF-8 字节为 token，词表大小为 256。`dataset.py` 滑窗切出输入，每个位置用下一个 token 作监督标签。 | 六行英文先分训练和验证再切窗。训练集 86 个样本，验证集 40 个样本。 |
| **7 训练、验证与 Checkpoint** | 使用交叉熵和 AdamW 更新，训练与验证分别统计每 token loss。Checkpoint 同时保存模型、优化器、轮次和随机状态。 | 固定样本过拟合测试全部预测正确。原版模型完成六轮训练，第 259 步的 Checkpoint 成功恢复并继续第 260 步。 |
| **8 自回归生成与命令行推理** | `inference.py` 逐步取最后位置的 logits，支持贪心、温度、Top-K、Top-P 和按概率采样。 | 固定种子可复现。原版模型输入 `red` 时，贪心生成得到 `red s s s s s s`。 |
| **9 Mini LLaMA 改造** | 接入 RMSNorm、相邻维度配对的 RoPE 和 SwiGLU，组成独立的 `MiniLLaMA`。 | 组装模型通过因果性和反传，另完成训练、Checkpoint 重载和命令行生成。 |
| **10 KV Cache** | `kv_cache.py` 实现动态与预分配两种模式，支持 Prefill、单 token Decode、分块 Prefill、重置和写入回滚。 | 逐段 logits 与完整前向对齐。用真实权重的短序列验收，最大误差约为 `7.15e-7`。 |
| **11 推理测量、导出与研究实验** | 测量三种缓存方式，导出 C 权重和逐层参考结果，完成 GQA/MQA、低精度缓存、恢复和调度实验。 | 45 组基准、21 个权重张量、37 项参考数据、独立 C 前向对照，以及四项实验的结果。 |

`B` 是 batch 大小，`T` 是序列长度，`C` 是隐藏维度，`H` 是 Query 头数，`D=C/H`，`V` 是词表大小。模型的每个位置用截至该位置的 token 计算下一 token 的 logits。

## 从训练到生成

原版 Mini GPT 的输入走 Token Embedding 和绝对位置 Embedding，再经 Pre-Norm Attention、GELU FFN 与残差连接。Mini LLaMA 保留因果 Attention 和残差结构，将 RMSNorm 放在子层之前，用 RoPE 旋转 Q、K，用 SwiGLU 调节逐 token 的特征。两者最终都由 LM Head 将隐藏向量投影为 `(B,T,V)`。

训练窗口长 `T+1`。例如 `ABCDE` 得到输入 `ABCD` 和标签 `BCDE`。在 `B=2,T=4` 时，每轮训练 43 批、验证 20 批。将 logits 和标签展开成 `(B*T,V)` 和 `(B*T,)` 后计算交叉熵。

| 模型 | 首轮训练 / 验证 loss | 第六轮训练 / 验证 loss | Checkpoint |
|---|---|---|---|
| Mini GPT | 5.4976 / 5.2879 | 3.0999 / 2.9717 | `checkpoints/mini_gpt_epoch6.pt` |
| Mini LLaMA | 5.6496 / 5.4378 | 3.1554 / 2.8971 | `checkpoints/mini-llama-v1.pt` |

Mini LLaMA 的固定小 batch loss 从 5.4323 降到 0.0522，8 个位置的下一 token 全部预测正确。独立重载后，同一验证批次的 logits 逐元素相同。用已训练权重对 `red` 贪心生成 12 个新 token，得到 `redeaneaneanean`。

## 第十阶段的缓存机制

Prefill 一次处理整个 prompt，逐层保存 RoPE 后的 K 和投影后的 V。Decode 送入上一步生成的新 token。若旧缓存长度为 `S`，本轮长为 `T_new`，注意力分数形状为 `(B,H,T_new,S+T_new)`。第 `i` 个新 Query 可以看至 Key 位置 `S+i`，这也是分块 Prefill 需要带偏移因果掩码的原因。

动态缓存沿序列维追加，预分配缓存按固定容量原地写入。有效数据为 `2 × 层数 × B × S × H_kv × D × 每元素字节数`。原始 Checkpoint、Batch 为 1 时，3 个有效位置共 384 B，容量 4 的预分配缓存占 512 B。真实 Checkpoint 输入 `re` 并生成两个 token 时，三条路径均输出 `reee`。

## 第十一阶段的交付

### 11.1 · 推理性能基准

用同一份 Mini LLaMA 权重，只把运行时上下文上限设为 128。Batch 取 1、2、4，prompt 长度取 8、16、32、64、96，生成长度取 8、16、32。45 组每种方式预热 2 次、正式测量 7 次，三种方式的贪心 token ID 均一致。CSV 记录 Prefill、TTFT、TPOT、ITL、吞吐与 KV 占用。GPU 显存列留空。

最终代码重跑时，Batch 为 4、prompt 为 96、生成 32 个 token 的 P50 如下。

| 模式 | TTFT（ms） | TPOT（ms） | Decode（token/s） | 持久 KV 分配 |
|---|---:|---:|---:|---:|
| 无缓存 | 1.557 | 1.978 | 2,022 | 0 |
| 动态缓存 | 1.460 | 0.689 | 5,805 | 63.5 KiB |
| 预分配缓存 | 1.597 | 0.752 | 5,317 | 64 KiB |

这一组中，动态缓存的 Decode 吞吐约为无缓存的 2.87 倍。全量结果、环境和曲线位于 `benchmarks/stage11_1_final_cpu/`。TTFT 从设备上的输入就绪到首个 token ID 可用，TPOT 从首步至最后一步计算平均间隔。计时包含贪心选择和 ID 拼接，分词、传输和文本解码在测量区间外。

### 11.2 · C 可读权重

`export_weights.py` 将 `mini-llama-v1.pt` 导出为 `exports/stage11/mini_llama_weights.bin`，配套 `weights_manifest.json`。二进制使用 56 字节头和连续的小端 FP32 数据。格式标识为 `MILLAW01`。头部依次包含版本、头部长度、词表大小、上下文容量、隐藏维度、层数、Q 头数、KV 头数、FFN 维度、标志位、RMSNorm epsilon 和 RoPE base。

权重按 Embedding、逐层 Attention 和 FFN、最终 RMSNorm、LM Head 顺序写入。矩阵保留 PyTorch 的 `(out_features,in_features)` 行优先布局，C 端使用与 `xWᵀ` 对应的乘法。清单记录每个张量的 shape、dtype、offset 和 nbytes。**21 个张量、23,256 B**，Python 逐个读回后与原 FP32 权重完全一致。

### 11.3 · Golden Reference 和 C 对齐

`export_reference.py` 以 `rede` 的 token ID `[114,101,100,101]` 为固定输入，在 eval、FP32 下导出 **37 项**参考数据。内容从 Embedding 出发，覆盖各层 RMSNorm、RoPE 前后的 Q/K、V、Attention 权重与输出、SwiGLU 及两次残差，最后保存完整 logits 和贪心 token。另有逐步 Decode 的缓存快照 `golden_kv_decode.json`。

`verify_reference.c` 独立读取两个二进制文件并执行前向。C 与 PyTorch 的 **35 个浮点张量**通过逐元素检查，另校验了输入 token 和贪心输出。全程最大绝对误差为 **9.54e-7**，最终 logits 的最大绝对误差为 **7.15e-7**，贪心 ID 都为 **97**（`a`）。这个程序可作为接下来复刻 C 推理的数值参照。

### 11.4 · 四项系统研究实验

三种注意力架构分别从头训练六轮。查询头都为 4，单头维度为 2。以下缓存数据取 Batch 为 1、prompt 为 32、生成 16 个 token，同一模型的带缓存与完整前向 logits 均通过对照。

| 架构 | KV 头数 | 参数量 | 有效 KV | 第六轮验证 loss |
|---|---:|---:|---:|---:|
| MHA | 4 | 5,800 | 6,016 B | 2.9104 |
| GQA | 2 | 5,672 | 3,008 B | 2.9282 |
| MQA | 1 | 5,608 | 1,504 B | 2.8838 |

| 实验 | 实测结果 |
|---|---|
| **低精度 KV** | 模型保留 FP32 计算，缓存用 FP16 存储并在点积前转回 FP32。分配从 8,192 B 降到 4,096 B。48 个位置的 argmax 全部一致，最大 logits 偏差为 `3.66e-4`。 |
| **缓存恢复** | 模拟第 0 层丢失 8 个位置的 K/V。用保留的 32 个 token 重建后填回丢失片段。最大 logits 偏差从约 `8.32e-2` 降到 `4.77e-7`，重建 P50 为 0.632 ms。 |
| **SLO 调度** | 用 CPU 实测服务时间回放同一条 8 请求到达轨迹。FIFO 单请求与最多 2 条同长度请求组批的 TTFT P95 分别为 40.39 ms 和 17.25 ms。在 TTFT ≤25 ms、TPOT ≤3 ms 的示例阈值下，达标数从 5/8 增至 8/8。 |

`research_stage11.py` 可以复现实验，`exports/stage11/research_results.json` 保存训练曲线、时延和每条请求的结果。调度结果来自服务时间回放，模型规模、输入与 SLO 阈值均为本项目的实验设置。

## 复现命令

在项目根目录运行以下 PowerShell 命令。绘图使用安装了 Matplotlib 的 Python，C 校验使用 GCC。

```powershell
.\.venv\Scripts\python.exe -B -m test.test_export
.\.venv\Scripts\python.exe -B .\benchmark.py --device cpu --output-dir .\benchmarks\stage11_1_final_cpu
py -B .\plot_benchmark.py .\benchmarks\stage11_1_final_cpu
.\.venv\Scripts\python.exe -B .\export_weights.py
.\.venv\Scripts\python.exe -B .\export_reference.py
gcc -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off .\verify_reference.c .\mini_llama.c -o .\exports\stage11\verify_reference.exe -lm
.\exports\stage11\verify_reference.exe .\exports\stage11\mini_llama_weights.bin .\exports\stage11\golden_reference.bin
.\.venv\Scripts\python.exe -B .\research_stage11.py
```

最终验收通过了 14 个测试模块及 `check_stage1.py`。至此，项目具备可训练的 PyTorch 模型、可校验的两种 KV Cache、可复现的 CPU Benchmark，以及接续 C 实现所需的权重和逐层参考数据。
