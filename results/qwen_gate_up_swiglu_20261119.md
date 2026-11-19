# Qwen 短 Decode 的 gate/up 投影与 SwiGLU 融合

## T4 服务热点

从已审计的 [Scheduler A/B/A](t4_lookup_gate_20261119.md) 的常规提示 GPU trace 逐步回放。模型有 24 层，`hidden_size=896`，`intermediate_size=4864`。根据 `[2×4864,896]` gate/up 权重、kernel 网格、每步 24 次调用和其后同样出现 24 次的 `mul_silu` 确认归因。三行使用 CUTLASS 投影，单行走 cuBLAS GEMV。LM head 和 drafter 取相邻前向注解之间的 GPU 事件。 [vLLM Qwen2 MLP 源码](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/model_executor/models/qwen2.py#L81)

| trace / 校验行数 | 图内前向 P50（μs） | 24 层 gate/up P50（μs） | 24 层 SwiGLU P50（μs） | 图外 LM head P50（μs） | 图外 n-gram kernel P50（μs） |
|---|---:|---:|---:|---:|---:|
| A1 / 3 | 4402.55 | 1916.11 | 59.68 | 1125.28 | 4.74 |
| B / 1 | 4568.07 | 1931.53 | 69.50 | 1339.74 | 5.79 |
| B / 3 | 4708.17 | 1964.49 | 69.63 | 1130.21 | 5.58 |
| A2 / 3 | 4594.81 | 1947.43 | 66.78 | 1127.49 | 5.38 |

A1 的 gate/up 约占图内前向 **43.5%**。两种验证宽度的投影都需要访问每层 16.625 MiB 的权重。B 单行的 LM head 反而比同组三行多约 **0.21 ms**，这是降宽没有改善整步时间的一处机制证据。实际 DRAM 利用率仍缺乏硬件计数器。 [原始 trace 归因](artifacts/gate_up_swiglu_20261119/t4_attribution.json)

## 候选和本地结果

一个 Triton kernel 将小 `M` FP16 投影和 SwiGLU 写回融合。用 `tl.dot` 做 FP32 累加，逻辑上将 gate/up 成对放进同一输出 tile，并在 kernel 内保留 FP16 投影和 SiLU 的舍入边界。保留 Qwen 原版 `[gate rows; up rows]` 权重布局，kernel 通过索引构造相邻逻辑列。该变体可直接从原权重读取，不依赖额外的打包副本。输出只写最终 `[M,4864]`，中间 `[M,9728]` 留在 kernel 内。 [vLLM CUDA 激活实现](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/csrc/activation_kernels.cu)

本地 RTX 3050 Ti Laptop 4 GiB，WSL，PyTorch 2.7.1+cu118，Triton 3.3.1。用固定 Qwen checkpoint 中第 0、12、23 层权重。对十条保存的请求做 teacher-forced 三行前向，取 MLP 输入，单行用对应第一行。基线在预分配输出上执行 `torch.mm` 和独立 Triton SwiGLU。两边均在 CUDA Graph 内计时。先测试 tile，再用三种路径交错复测，并比较是否需要物理重排权重。

| 层 | 三行基线（μs） | 三行融合、原权重布局（μs） | 耗时下降 | 最大绝对差 |
|---:|---:|---:|---:|---:|
| 0 | 104.89 | 95.19 | 9.24% | 0 |
| 12 | 104.77 | 95.33 | 9.01% | 0 |
| 23 | 104.73 | 94.86 | 9.42% | 0 |

三行的 30 组所测输出与本地基线完全相同。单行耗时下降 1.6%–1.8%，同一容差 `atol=0.002, rtol=0.006` 下通过。单行最大绝对差为 0.0078125。测量覆盖单算子，vLLM 整网数值和服务延迟待验证。 [选中配置的原始计时](artifacts/gate_up_swiglu_20261119/local_layout_ab.json) · [完整 tile 扫描](artifacts/gate_up_swiglu_20261119/local_tuning.json)

## Colab T4 实测与回归归因

用同一组权重、层和 teacher-forced 输入，在 Tesla T4 / SM75、PyTorch `2.14.0+cu130`、Triton `3.8.0` 与固定 vLLM wheel 上复测。每组 10 个输入，图内交错测五轮。真实 CUDA SwiGLU 参考与 Triton 两阶段参考的耗时接近，两种融合布局均有明显性能回归。以下取三行 P50，与 PyTorch 投影加原生 vLLM CUDA SwiGLU 比较。

| 层 | 原生两阶段（μs） | 融合，原布局（μs） | 融合，重排布局（μs） | 原布局耗时倍数 | 原布局最大绝对差 |
|---:|---:|---:|---:|---:|---:|
| 0 | 80.704 | 465.387 | 466.051 | 5.77× | 0.000977 |
| 12 | 80.320 | 461.760 | 467.182 | 5.75× | 0.000244 |
| 23 | 81.186 | 460.441 | 467.118 | 5.67× | 0.015625 |

三层的单行候选也由约 79–81 μs 增到 464–497 μs。全部被测输出通过预设 `atol=0.002, rtol=0.006` 的逐元素容差。这是算子层正确性，T4 上没有验证整网逐 token 一致性。 [T4 原始计时](artifacts/gate_up_swiglu_20261119/t4_microbench.json)

从本次运行的 Triton JIT 缓存导出四份 `_dot_fused.ptx`，覆盖 1/3 行和两种权重布局。独立复核了原始文件哈希，四份 PTX 均为 `sm_75`，每份 **`mma.sync`、`wmma.mma` 均为 0**，均静态出现 **512 条 FP32 FMA**。固定 Triton 编译器在 T4 上把 FP16 `tl.dot` 降低到 FP32 FMA 路径，与此前 Attention 中已验证的 SM75 编译限制一致。这个 kernel 的 tile 在内部仍计算 16 行并 mask 写回；T4 上的 FMA 路径无法复用 Tensor Core 执行形状。静态指令证明编译选择，不代表动态指令数或硬件计数器。 [实际 PTX、TTGIR 和元数据](artifacts/gate_up_swiglu_20261119/t4_ptx.zip) · [此前 SM75 对照](t4_attention_codegen_20261103_summary.md)

候选保留为实验，不集成到 T4 服务。后续如继续算子融合，应对照同一 T4 原生投影，采用能在 SM75 发出 Tensor Core 指令的实现。当前复现脚本仅执行算子微基准。

```bash
python cloud/make_qwen_gate_up_colab.py --output dist/qwen_gate_up_swiglu_colab.py
```
