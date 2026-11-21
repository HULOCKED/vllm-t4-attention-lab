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

用本机 RTX 3050 Ti 上的 Hugging Face 实现输入相同 token 历史，原投影在两处分歧位置的这两个候选分别都得到 20.796875 和 13.515625。固定原版 KV 历史，只替换最后一步 24 层的 gate/up+SwiGLU，候选分差分别变为 0.015625 和 0.0078125。本机结果确认这两个样本对 FP16 算术差异敏感。 [本机固定历史记录](artifacts/gate_up_swiglu_20261119/local_serving_drift.json)

## T4 固定历史诊断

在同一 wheel 和相同 CUDA Graph 配置下，两个分歧样本各重放三次。对照与融合版在首处分歧前的 token 历史完全一致。普通与带 top-logprobs 的请求选出了相同结果。下表的分差为原版所选 token 的 logprob 减去融合版所选 token 的 logprob，三次重复一致。 [Colab 文件查看器读取的诊断报告](artifacts/gate_up_swiglu_20261119/t4_serving_drift_report.json)

| 样本 | 首处分歧 | 基线分差 | 融合分差 |
|---|---:|---:|---:|
| 自然提示词 1 | token 18 | +0.03125 | 0 |
| 固定 128 token 提示词 22 | token 13 | +0.0078125 | 0 |

两处原本领先的候选都在融合版中变为分数相同。此时融合版选中了两者中较小的 token ID。结果确认分歧发生在 FP16 近邻分数的决策边界，尚不能据此把 T4 偏差唯一归因给投影归约或激活函数。

额外做了指数函数的单变量对照。上游公开实现的 SiLU 使用 `expf`，之前融合实现用 `__expf`。RTX 3050 Ti 上枚举全部 63,488 个有限 FP16 位模式，转回 FP16 后有两个 SiLU 结果发生位级变化。保留 MMA 投影和权重布局，用 `expf` 取代 `__expf` 后，自然提示词的本机两个目标 logits 从差 0.015625 变为同分，固定 128 组仍相差 0.0078125。T4 服务需要单独验证输出一致性和 TPOT。 [本机位模式比较](artifacts/gate_up_swiglu_20261119/local_silu_epilogue_bits.json) · [精确指数本机回放](artifacts/gate_up_swiglu_20261119/local_precise_silu_drift.json) · [上游 SiLU 实现](https://github.com/vllm-project/vllm/blob/main/csrc/activation_kernels.cu)

### 精确 SiLU 的 T4 服务复测

在同一 wheel、同一负载和同一 CUDA Graph 配置下重做 144 个请求的 A/B/A。原版 P50 取 A1 与 A2 的均值。

| 请求组 | A1 (ms) | 精确 SiLU 融合版 (ms) | A2 (ms) | TPOT P50 下降 |
|---|---:|---:|---:|---:|
| 自然提示词 | 5.454 | 5.043 | 5.510 | 8.02% |
| 固定 128 token 提示词 | 5.507 | 5.077 | 5.562 | 8.27% |

轨迹和安装源码校验通过，逐 token 一致性仍失败。单独替换指数函数不足以满足现有正确性门槛，该版本保留为实验候选。当前仓库保存了从 Colab 报告读取的字段，完整 ZIP 的校验值由运行单元格输出。 [复测摘要](artifacts/gate_up_swiglu_20261119/t4_precise_silu_serving_summary.json)

诊断版增加了 `--isolate-projection`。它只替换最后一步的 gate/up 投影，后接同一 PyTorch SiLU，前面的 token 和 KV 历史沿用原版。已在 RTX 3050 Ti 上用三个合成 FP16 输入验证分离后的 CUDA 投影和参考实现。每组 9,728 个投影值中分别有 56、40、50 个值不同，最大绝对误差分别为 0.001953125、0.0009765625、0.001953125。该次结果确认在进入 SiLU 前就可能出现 FP16 差异。对应 T4 请求的分歧来源仍需在真实隐状态上隔离。 [固定历史诊断脚本](../benchmarks/probe_qwen_mma_drift_local.py)

```bash
python cloud/make_qwen_mma_serving_colab.py --output dist/qwen_mma_serving_colab.py
python cloud/make_qwen_mma_serving_colab.py --diagnose-drift --output dist/qwen_mma_drift_colab.py
python cloud/make_qwen_mma_serving_colab.py --precise-silu --output dist/qwen_mma_precise_silu_colab.py
python benchmarks/probe_qwen_mma_drift_local.py --model dist/qwen05b_snapshot \
  --archive results/artifacts/gate_up_swiglu_20261119/t4_serving_aba.zip \
  --precise-silu --isolate-projection \
  --output dist/qwen_mma_drift_local.json
```

### T4 上分别替换投影和激活

在同一固定 wheel 上，四臂均固定 CUDA Graph 模式。A1 沿用原生路径，P 只替换 gate/up 投影，E 只替换 SwiGLU 并使用原融合版的快速指数，B 使用完整融合。每个分歧样本每臂各重放三次。首处分歧前的 token 历史一致，普通和采集 logprobs 的请求选出的 token 一致。跟踪用的独立请求确认四臂各有 8 次 CUDA Graph replay，P/E/B 各执行 192 次对应的候选核。下面是原版所选 token 减去融合版所选 token 的 logprob。

| 样本 | A1 | P 只换投影 | E 只换激活 | B 完整融合 |
|---|---:|---:|---:|---:|
| 自然提示词，token 18 | +0.03125 | 0 | 0 | 0 |
| 固定 128 token，token 13 | +0.0078125 | −0.0078125 | 0 | 0 |

在这两个案例中，投影差异和快速 SiLU 路径各自足以触发同一 token 翻转。固定 128 组中，投影臂使原候选真正落后，激活臂使两者并列。该实验控制离散 token 历史，无法保证跨臂各层隐状态逐位一致。ZIP 由 Colab 写入 `qwen_mma_serving_rs6hsxw3/qwen_mma_isolation_t4.zip`，校验值 `10fee6d10d160fee85a0be7d2ee449a49389f22b20169f21d2c39e08ec81ca64`。 [四臂原始报告](artifacts/gate_up_swiglu_20261119/t4_serving_isolation_report.json)

### 缩短 FP32 累加链

候选在同一个 warp 内把 112 个 K 分片交错分给独立的 FP32 寄存器累加器，最后做树形求和。8 链时每条链只串行累加 14 次。布局和读取量跟原融合路径一样，最终仍一次写出 SwiGLU 输出。

RTX 3050 Ti 用 Qwen 第 0、12、23 层真实权重和每层 6 个合成 FP16 输入，比较 175,104 个 gate/up 投影元素。FP64 矩阵乘后再转 FP16 作为数值参照。原 PyTorch 投影距 FP64 参照有 136 个不同值。

| FP32 累加链 | 与原投影不同 | 与 FP64→FP16 不同 | 三层 CUDA Graph 中位数范围 |
|---:|---:|---:|---:|
| 1 | 1,032 | 1,012 | 93.97–94.33 μs |
| 2 | 574 | 553 | 94.14–94.55 μs |
| 4 | 348 | 308 | 94.22–94.71 μs |
| 8 | 248 | 200 | 94.42–94.95 μs |

8 链使相对 FP64 的差异减少 80.2%，三个层分别增加 0.62、0.21、0.45 μs。拆开的投影和激活与融合输出逐位相等，额外在本机验证了 1/8 链、快速/精确指数四种组合各三轮 CUDA Graph 重放。 [本机原始计时与误差](artifacts/gate_up_swiglu_20261119/local_mma_register_chains.json)

```bash
python cloud/make_qwen_mma_serving_colab.py --isolate-drift --output dist/qwen_mma_isolation_colab.py
python benchmarks/bench_qwen_mma_chains.py --snapshot dist/qwen05b_snapshot \
  --output dist/qwen_mma_chains_local.json
python cloud/make_qwen_mma_serving_colab.py --precise-silu --mma-chains 8 --check-epilogue \
  --output dist/qwen_mma_chains8_colab.py
```

### 8 链 + 精确 SiLU 的 T4 服务验收

针对安装 wheel 中的原生 `silu_and_mul`，直接校验 63,488 种有限 FP16 gate 编码和 7 个固定 up 值，共 444,416 个输入对。精确 SiLU 的输出全部逐位一致。该覆盖集固定 up 取值。

随后运行同配置 144 请求 A/B/A。CUDA Graph 跟踪和源码校验通过，A1、A2 的生成完全一致。融合臂计时如下。

| 请求组 | A1 TPOT P50 | B TPOT P50 | A2 TPOT P50 | 下降 | 逐 token 分歧 |
|---|---:|---:|---:|---:|---:|
| 自然提示词 | 5.469 ms | 5.084 ms | 5.568 ms | 7.87% | 6/24 |
| 固定 128 token | 5.516 ms | 5.129 ms | 5.637 ms | 8.02% | 1/24 |

在原融合版的分歧之外，本轮自然提示词索引 7、15、23 均在第 10 个输出 token 出现新增分歧。候选继续处于实验状态。缩短累加链让单算子结果更接近 FP64，但服务的逐 token 分歧从原融合版的 4/48 增至 7/48。下一轮若要求严格复现，应先固定原投影的 FP16 输出作为验收门槛。 [T4 位级检查与服务报告摘要](artifacts/gate_up_swiglu_20261119/t4_mma_chains8_serving_summary.json)
