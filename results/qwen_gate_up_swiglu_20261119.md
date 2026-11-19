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

下一轮 T4 用固定 vLLM wheel 对比 PyTorch 投影 + 原生 CUDA SwiGLU、PyTorch 投影 + Triton SwiGLU，以及两种 64×64 融合布局。优先确认原布局候选在 T4 的绝对性能和实际精度，再决定是否接入 Qwen2 MLP。Colab 脚本可在本地生成。

```bash
python cloud/make_qwen_gate_up_colab.py --output dist/qwen_gate_up_swiglu_colab.py
```
