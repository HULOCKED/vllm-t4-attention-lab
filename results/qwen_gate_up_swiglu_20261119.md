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

Triton 候选保留为微基准。复现上述 T4 实验：

```bash
python cloud/make_qwen_gate_up_colab.py --output dist/qwen_gate_up_swiglu_colab.py
```

## 原生 CUDA Tensor Core 路径

用 NVRTC 编译 CUDA 原型，通过 `mma.sync.aligned.m16n8k8` 执行 FP16 投影并做 FP32 累加。每个 warp 把同一神经元的 gate 和 up 分配在同一个线程的累加寄存器上，融合 SwiGLU 后直接写输出。用原权重布局和一次性预重排布局对照。重排把同一个 K 分片的多个神经元权重放到相邻地址，使 warp 的读取更连续。一份重排权重为每层 16.625 MiB。当前实验保留原权重作参考，部署若同时保留两个布局，24 层会额外占用 399 MiB。 [原型](../kernels/qwen_swiglu_mma.cu) · [PTX MMA 指令与片段布局](https://docs.nvidia.com/cuda/archive/11.8.0/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

在本机 RTX 3050 Ti 上沿用三层真实权重、十条请求的 teacher-forced MLP 激活和相同误差容限。1/3 行各 30 组输入，14 个 CUDA 变体全部通过。每个配置做五轮 CUDA Graph 交错计时。下表固定使用原布局 8 warps、split-K 8 和重排布局 4 warps、split-K 1。同体积流式读取对照读取相同的重排权重，按块求和以保留实际读取。单位均为 μs。

| 三行 / 层 | 两阶段基线 | CUDA 原布局 | CUDA 重排 | 同体积流式读 | 重排耗时下降 |
|---|---:|---:|---:|---:|---:|
| 0 | 104.63 | 96.69 | 94.23 | 94.22 | 9.94% |
| 12 | 104.90 | 96.97 | 94.29 | 94.28 | 10.11% |
| 23 | 104.61 | 96.73 | 94.26 | 94.25 | 9.90% |

相同 4 warps、split-K 1 时，三行的原布局耗时为 115.15–116.20 μs，重排后为 94.23–94.29 μs。单行的重排耗时为 93.96–94.56 μs，两阶段基线为 96.90–97.56 μs。候选与流式读的耗时接近，说明本机在这组输入上进一步提高算术效率的空间有限。流式读提供经验对照，DRAM 实际吞吐和缓存命中率仍需硬件计数器。 [原始数据](artifacts/gate_up_swiglu_20261119/local_cuda_mma.json)

本机工具链编译的 `sm_75` PTX 中有 112 条静态 `mma.sync.aligned.m16n8k8` 指令，覆盖 28 个导出入口。 [本机 SM75/SM86 PTX](artifacts/gate_up_swiglu_20261119/local_cuda_mma_ptx.zip)

```bash
python cloud/make_qwen_gate_up_colab.py --cuda-mma --output dist/qwen_gate_up_mma_colab.py
```

## T4 原生 CUDA 实测

同一固定 wheel 和真实激活用 CUDA Graph 测得以下 P50，单位为 μs。CUDA 重排固定使用 8 warps、split-K 1。60 组输入与 `torch.mm` 加原生 vLLM SwiGLU 的参考比较，全部通过预设容差。该配置最大绝对差为 0.00390625。随结果导出的实际 SM75 PTX 含 112 条静态 MMA 指令。 [T4 原始计时和 PTX](artifacts/gate_up_swiglu_20261119/t4_cuda_mma.zip)

| 层 | 输入行数 | 原生两阶段 | CUDA 重排 | 同体积流式读 | 耗时下降 |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 89.58 | 66.03 | 66.12 | 26.29% |
| 12 | 1 | 81.26 | 66.26 | 66.10 | 18.45% |
| 23 | 1 | 82.07 | 66.33 | 66.02 | 19.18% |
| 0 | 3 | 83.16 | 67.02 | 65.79 | 19.40% |
| 12 | 3 | 83.56 | 67.16 | 65.96 | 19.63% |
| 23 | 3 | 83.80 | 67.21 | 65.87 | 19.80% |

第 0 层单行基线的五轮样本横跨 81.52–110.20 μs。其余两层单行下降约 18%–19%，三行的结果更一致。保留原权重布局时，CUDA 中最快的配置也在约 95–98 μs。重排后接近同体积流式读取的耗时，说明访问布局是这条 CUDA 路径的关键性能因素。硬件实际 DRAM 吞吐仍没有计数器读数。

## 服务验证

服务候选通过临时 Python overlay 注入固定版本的 `Qwen2MLP`。融合分支只接收单行、连续、FP16 的 SM75 输入，在本实验的多 token 提示词和串行请求中对应单路 Decode。三臂固定为同一 `FULL_DECODE_ONLY` CUDA Graph 配置，关闭 `torch.compile` 并固定 512 MiB KV cache。实验比较两组串行请求的 TPOT、TTFT、完整生成 token ID 和单独采集的 GPU trace。trace 核对 B 是否执行八步共 192 次融合核，以及 A1/A2 是否保持 CUDA Graph replay 且没有融合核。两份权重布局同时驻留，候选增加约 399 MiB 权重显存。

T4 完成了 144 个串行请求的 A/B/A。各臂两组各 24 请求，每个生成 64 token。ZIP 中 31 份文件的 SHA256 已逐项核对，安装目录里的源码 SHA256 校验通过。P50 TPOT 如下，以两次原版 P50 的均值为降幅分母。 [原始端到端记录](artifacts/gate_up_swiglu_20261119/t4_serving_aba.zip)

| 请求 | A1 (ms) | CUDA (ms) | A2 (ms) | TPOT 下降 | 原版漂移 |
|---|---:|---:|---:|---:|---:|
| 自然提示词 | 5.566 | 5.142 | 5.721 | 8.88% | 2.75% |
| 固定 128 token 提示词 | 5.636 | 5.202 | 5.814 | 9.14% | 3.10% |

逐步重读 rank0 trace。三臂各有 8 个单路 Decode 步和 8 次 CUDA Graph launch。A1、A2 每步各有 24 个对应网格的 gate/up GEMV 和 24 个 SiLU 核，B 每步有 24 个融合核。两个原版臂的目标算子合计 GPU 时间 P50 分别为 1954.2、1951.8 μs，融合臂为 1602.3 μs，约省 0.35 ms / step。GPU step span 的 P50 相应为 4158.2、3748.5、4094.0 μs。

**逐 token 验证失败。** A1 与 A2 的 48 条对照输出一致，B 有 4/48 条分歧，对应两条独立输入。自然提示词中索引 1、9、17 是同一个提示词的重复，第 18 个 token 由 105053 变为 14777。固定 128 token 组的索引 22 在第 13 个 token 由 10668 变为 8720。因此本轮端到端降幅只作为实验观测，候选保持实验状态。

用本机 RTX 3050 Ti 上的 Hugging Face 实现输入相同 token 历史，原投影在两处分歧位置的这两个候选分别都得到 20.796875 和 13.515625。固定原版 KV 历史，只替换最后一步 24 层的 gate/up+SwiGLU，就分别打破了 0.015625 和 0.0078125 的分数平局。本机结果确认分歧样本对 FP16 算术差异敏感，实际 T4 分数和出错算术环节仍待测。 [本机固定历史记录](artifacts/gate_up_swiglu_20261119/local_serving_drift.json)

```bash
python cloud/make_qwen_mma_serving_colab.py --output dist/qwen_mma_serving_colab.py
python cloud/make_qwen_mma_serving_colab.py --diagnose-drift --output dist/qwen_mma_drift_colab.py
python benchmarks/probe_qwen_mma_drift_local.py --model dist/qwen05b_snapshot \
  --archive results/artifacts/gate_up_swiglu_20261119/t4_serving_aba.zip \
  --output dist/qwen_mma_drift_local.json
```
