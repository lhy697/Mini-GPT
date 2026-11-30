# Mini GPT 从零实现

用 PyTorch 从零实现小型自回归语言模型。项目包含带绝对位置 Embedding 的 Mini GPT，以及带 RoPE、RMSNorm、SwiGLU 和 KV Cache 的 Mini LLaMA。第 11 阶段还实现了 CPU 推理基准、C 可读权重导出和逐层数值校验。

## 项目结构

| 路径 | 内容 |
|---|---|
| `model.py`、`mini_llama.py` | 两个模型的入口 |
| `embedding.py`、`attention.py`、`normalization.py`、`ffn.py`、`rope.py` | 手写 Transformer 运算 |
| `tokenizer.py`、`dataset.py`、`data/raw.txt` | UTF-8 字节 tokenizer、训练样本切窗和六行英文小语料 |
| `train_mini_llama.py`、`inference.py`、`kv_cache.py` | 训练、采样和动态及预分配缓存 |
| `benchmark.py`、`plot_benchmark.py`、`benchmarks/stage11_1_final_cpu/` | 性能基准、作图和实测数据 |
| `export_weights.py`、`export_reference.py`、`verify_reference.c` | 导出权重与中间张量，并用 C 对齐 PyTorch |
| `inference.c`、`mini_llama.c` | 独立的 C 贪心推理命令和共享前向实现 |
| `research_stage11.py`、`exports/stage11/` | GQA/MQA、低精度缓存、缓存恢复和 SLO 调度实验 |
| `test/`、`docs/` | 测试、阶段 1–11 总结和 KV Cache 说明 |

## 运行

已验证环境为 Windows 11、Python 3.14.2 和 PyTorch 2.14.1 CPU 版。运行 Python 脚本需要 PyTorch，绘图需要 Matplotlib，C 校验使用 GCC。

从仓库根目录在 PowerShell 执行。下面的生成命令使用随项目提供的小型权重。

```powershell
python -m test.test_kv_cache
python -m test.test_export
python inference.py --checkpoint checkpoints/mini-llama-v1.pt --prompt "re" --max-new-tokens 2 --temperature 0 --kv-cache preallocated
python benchmark.py --device cpu --output-dir benchmarks/cpu_repeat
python plot_benchmark.py benchmarks/cpu_repeat
```

要重新训练并保留原 Checkpoint，可指定新文件名。

```powershell
python train_mini_llama.py --checkpoint checkpoints/mini-llama-retrained.pt
```

### C 贪心推理

在仓库根目录用 GCC 编译，直接读取仓库中的二进制权重。运行 CLI 只需要编译后的程序和权重文件。

```sh
gcc -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off inference.c mini_llama.c -o inference.exe -lm
./inference.exe exports/stage11/mini_llama_weights.bin "rede" 12
python -m test.test_c_inference
```

输入为非空 UTF-8 prompt，token 数为非负整数。标准输出为一行空格分隔的新 token ID。每一步按字节保留最后一个上下文窗口，并以贪心方式选取下一个 token，与 Python 的无缓存生成一致。对照测试需要 PyTorch 和 GCC。

## 实验结果

- 两种 KV Cache 在固定输入上的 logits 均与完整前向对齐。
- 最终 CPU Benchmark 覆盖 45 组输入和三种缓存方式，各组的贪心输出均一致。
- C 前向逐层对齐了 35 个浮点张量，最大绝对误差为 `9.54e-7`。

完整步骤和验收数据见[阶段 1–11 总结](docs/MiniGPT_Stages_1_to_11_Summary.md)和[第十阶段 KV Cache](docs/MiniGPT_Stage10_KV_Cache.md)。
