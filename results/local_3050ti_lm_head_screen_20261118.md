# 单路 Decode 的 LM head 归因与受保护 INT8 筛选

## T4 原始证据

对 [vLLM 采样 A/B/A 原始 trace](artifacts/serving_greedy_sampler_20261118/evidence.zip) 逐步对照。三组都有 64 次相同 cuBLAS GEMV，每次在同一 GPU stream 上先于采样开始。候选组 GPU kernel 累计 **85.47 ms**，单次中位数 **1.336 ms**，GEMV 结束到采样开始的中位间隔 **12.480 μs**。同一次请求中，上一轮替换采样链节省约 **0.82 ms**。

CUDA correlation ID 在原版关联到 `aten::linear → aten::matmul → aten::mm`。此 trace 的 CPU 事件没有记录输入维度。GPU launch 的 `grid=(9496,1,1)`、`block=(8,16,1)` 与 `9496 × 16 = 151936` 的词表规模吻合。结合源码里“取最后一行 hidden state → `compute_sample_logits` → `lm_head` → sampler”的顺序，将该 GEMV 归因到全词表投影。Qwen 配置为 hidden size 896、词表 151936，且输入 embedding 与 LM head 共享权重。 [vLLM GPU ModelRunner](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/v1/worker/gpu/model_runner.py#L1706) · [vLLM Qwen2 LM head](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/model_executor/models/qwen2.py#L512) · [Qwen 模型配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json)

每步单行投影 `[1,896] × [896,151936]` 涉及约 **259.66 MiB** FP16 权重。该数值是张量字节数。实际 DRAM 流量需要硬件计数器测量。先在本地 3050 Ti 将同一输入复制到 2、3、4、8、16、32 行并保留首行输出，探查切换 cuBLAS 路径的可能性。原单行约 1.581 ms，复制后的最快点约 1.570 ms，另外一次 `torch.mv` 亦约 1.570 ms。简单复制的收益幅度很小，且测试输入的 FP16 logits 最大差值为 0.0625。

## 候选实现

```text
Decode hidden state
        ↓
全词表 INT8 点积，给每个 token 计算分数上下界
        ↓
只读仍可能胜出的 FP16 权重行，更新分数上下界
        ↓
赢家的下界严格大于其他 token 的上界？
        ├─ 是 → 返回赢家 token ID
        └─ 否 → 完整 FP16 GEMV + argmax
```

量化误差的基础界为 `|w·x − ŵ·x| ≤ ‖w−ŵ‖₂ × ‖x‖₂`。实现对固定的 896 元点积加浮点裕量，并在 FP16 输出精度下比较区间。它保留原 FP16 权重，加上约 131.57 MiB 的 INT8 索引和元数据。与 cuBLAS 的 token 一致性由逐输入对照验证。遇到未通过区间检查的输入会在筛选之后重跑原整词表投影。

## 本地实验方法

RTX 3050 Ti Laptop 4 GiB、WSL、PyTorch 2.7.1+cu118、Triton 3.3.1。使用固定版本的真实 Qwen 权重，按服务实验的 FP16 配置转换。Transformers 4.51.3 用 8 条中英短提示词逐条生成。每条采集 32 个单 token Decode hidden state，合计 256 个，排除 Prefill。通过固定生成长度获得等量样本。对每个输入按 A/B、B/A 交替顺序比较原版 `argmax(x @ W.T)` 与候选，并在每条路径结束后同步。每次都比对 token ID，额外检查全零输入的并列回退。计时只包含 LM head 到 token ID，包含候选的 CPU/GPU 同步。独立 CUDA event 计时在代表性输入上重复，用于拆解快路径和回退开销。

两次实验均是每种 block 配置 **256/256 token ID 一致**，其中 **245/256** 走快路径，**11/256** 回退。下面用每个输入的整条路径 wall time 统计，单位为 ms，含快路径和回退。

| 轮次 | 每块词表行数 | 平均 A → B | P50 A → B | P95 A → B |
|---|---:|---:|---:|---:|
| 1 | 8 | 1.829 → 1.664 | 1.590 → 1.495 | 2.823 → 2.757 |
| 1 | 16 | 1.886 → 1.947 | 1.653 → 1.817 | 2.646 → 3.382 |
| 1 | 32 | 1.883 → 1.740 | 1.572 → 1.550 | 3.569 → 3.134 |
| 2 | 8 | 1.849 → 1.925 | 1.594 → 1.705 | 2.613 → 3.320 |
| 2 | 16 | 1.819 → 1.805 | 1.565 → 1.590 | 2.511 → 3.249 |
| 2 | 32 | 1.795 → 1.877 | 1.563 → 1.627 | 2.463 → 3.415 |

CUDA event 计时中，32 行配置的代表性快路径在两轮分别比对应基线耗时低 **26.0%** 和 **17.9%**，回退均约 **3.5 ms**。逐样本实际延迟的收益随轮次变化，第二轮所有配置的 P95 均上升。额外权重占用和需要主机同步才能决定是否回退，也增加了接入 vLLM CUDA Graph 的成本。本轮将方案停在原型，保留服务实现与此前验证的 Attention 优化。数据只覆盖该模型、此提示词集和本机单行投影，服务 TPOT 需要在完整端到端实验中单独验证。 [首轮 JSON](artifacts/lm_head_screen_20261118/qwen_decode_run1.json) · [复测 JSON](artifacts/lm_head_screen_20261118/qwen_decode_run2.json)

后续用等大小读取对照验证了权重读取的代价，并实测了可捕获为 CUDA Graph 的 12 位无损表示。 [访存归因与无损原型](local_3050ti_lm_head_traffic_20261118.md)

## 2026-11-26 · 筛选区间分块归约

重新读取单路 vLLM 的 A1/A2 rank0 GPU trace。两臂中，`grid=(9496,1,1)` 的全词表 GEMV 均调用 9 次，单次中位耗时分别为 1.332 和 1.331 ms。选择复查 LM head 筛选开销。原筛选在两次打分后把全词表上下界交给 PyTorch 做全局归约和 top-k。候选在 Triton block 内先归约，最终只遍历每块的赢家下界、索引以及排除该赢家后的对手上界。比较仍使用原来的 FP16 舍入区间。最大下界没有严格超过其他 token 的上界时，走同一 cuBLAS FP16 投影和 argmax。 [T4 基线原始 trace](artifacts/gate_up_swiglu_20261119/t4_serving_aba.zip)

本地用 8 条请求的 256 个 Qwen Decode 激活，在相同 INT8 权重和同一输入上对照两种归约与 cuBLAS。16 行和 32 行配置均精确匹配旧筛选的 245 次认证和 11 次回退，所有输出 token ID 均匹配 cuBLAS。全零输入触发回退，返回并列中的首个 token ID。三轮按输入轮换三条路径的先后顺序。表中 P50/P95 取三轮对应统计量的中位数，单位为 ms。

| 每块行数 | 指标 | cuBLAS + argmax | 旧全向量筛选 | 新分块筛选 |
|---:|---|---:|---:|---:|
| 16 | 完整路径 P50 | 1.531 | 1.263 | 1.108 |
| 32 | 完整路径 P50 | 1.396 | 1.131 | 0.994 |
| 32 | 完整路径 P95 | 1.452 | 1.504 | 1.362 |
| 32 | GPU Graph 中位时间 | 1.465 | 0.890 | 0.855 |

完整路径计入主机读取认证结果和 FP16 回退。32 行配置相对旧筛选的 P50 降低约 12.2%，相对 cuBLAS 降低约 28.8%。按认证结果分组，32 行候选的快路径中位数为 0.994 ms，回退为 2.410 ms，后者仍高于该组原生的 1.393 ms。独立 GPU Graph 测量固定输入，仅测筛选和认证自身。候选保持为独立 LM head 贪心原型，服务接入仍需处理运行时回退。 [RTX 3050 Ti 原始逐样本数据](artifacts/lm_head_screen_20261118/block_reduce_local_20261126.json)

### Tesla T4 复测

Colab Tesla T4 使用 PyTorch 2.14.0+cu130、Triton 3.8.0、Transformers 5.22.2，以及同一 Qwen 模型快照和提示词。使用各自环境中的模型生成激活。两种块大小在三轮内均与当前环境的 cuBLAS 逐输入匹配，244/256 个输入通过认证，12/256 走原版回退。全零并列用例通过。下表采用与本地相同的统计口径，单位为 ms。

| 每块行数 | 指标 | cuBLAS + argmax | 旧全向量筛选 | 新分块筛选 |
|---:|---|---:|---:|---:|
| 16 | 完整路径 P50 | 1.400 | 0.939 | 0.872 |
| 16 | 完整路径 P95 | 1.437 | 1.472 | 1.103 |
| 16 | GPU Graph 中位时间 | 1.372 | 0.765 | 0.631 |
| 32 | 完整路径 P50 | 1.407 | 0.987 | 0.938 |
| 32 | 完整路径 P95 | 1.433 | 1.899 | 2.237 |

T4 上选 16 行作为后续原型配置。相对原 cuBLAS 路径，完整路径 P50 降低 37.7%，相对同量化数据的旧筛选降低 7.1%，后者隔离了分块归约的收益。32 行配置相对 cuBLAS 的 P50 降低 33.3%，P95 升高 56.1%，三轮 P95 范围为 1.066–2.301 ms。回退比例为 4.7%，接近 P95 的分位边界。当前测的是从单个 hidden state 到贪心 token ID 的完整独立路径，优化的 vLLM 服务 TPOT 尚未测量。 [T4 逐轮计时及 Colab 原始数据校验值](artifacts/lm_head_screen_20261118/block_reduce_t4_20261126.json)

```bash
python benchmarks/bench_lm_head_screen_reduce.py --snapshot dist/qwen05b_snapshot \
  --output dist/lm_head_screen_reduce_local.json
python cloud/make_lm_head_screen_reduce_colab.py --output dist/lm_head_screen_reduce_colab.py
```

### 复现

准备 [Qwen 固定版本本地快照](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)，包含模型配置、分词器、生成配置和 `model.safetensors`。本轮 checkpoint SHA256 为 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。

```bash
python -m pip install 'transformers==4.51.3'
python benchmarks/bench_lm_head_screen.py \
  --decode-snapshot dist/qwen05b_snapshot \
  --output dist/lm_head_screen_qwen_decode.json
```

## CUDA Graph 设备端回退

为消除主机读取认证标志的同步，新原型在同一张图里执行 Triton 筛选，再用 CUDA Graph IF 节点读取 GPU 布尔标志。只有未认证时才执行原始 FP16 cuBLAS 投影和 argmax，并覆盖候选 token ID。每次 replay 都重新计算标志。额外的验证图在分支体中写入一个 GPU 标记，以检查实际是否进入回退。计时图取消标记写入。

测试包含旧的主机分支、cuBLAS Graph 和带 IF 节点的 Graph。三轮轮换顺序，检查 256 个真实 Decode 激活和全零并列输入，分别统计认证通过、实际回退和所有真实输入。T4 的 PyTorch 2.14.0+cu130 通过条件节点探针、带分支标记的 replay 校验和 token ID 对照。244/256 个真实输入通过认证，12/256 个实际回退。全零样本验证分支切换和并列时返回索引 0，未纳入计时。WSL RTX 3050 Ti 的 PyTorch 2.7.1+cu118 未提供条件节点捕获接口，能力探针在本机停在导出符号检查。 [CUDA 条件节点](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) · [PyTorch 2.14 条件节点实现](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/_higher_order_ops/cudagraph_conditional_nodes.py)

T4 上每轮每条路径计时 256 个真实输入。下表取三轮同一指标的中位数，单位为 ms。GPU 时间使用 CUDA event，wall time 计入 CPU 提交和完成等待。

| 测量 | cuBLAS + argmax Graph | 筛选 + CPU 分支 | 筛选 + CUDA Graph IF |
|---|---:|---:|---:|
| GPU P50 | 1.369 | — | 0.659 |
| GPU P99 | 1.388 | — | 2.034 |
| Wall P50 | 1.404 | 0.939 | 0.696 |
| Wall P95 | 1.428 | 2.262 | 0.913 |
| Wall P99 | 1.512 | 2.404 | 2.076 |
| 12 个实际回退样本的 Wall P50 | 1.411 | 2.372 | 2.058 |

Graph IF 相对原版 Graph 的 wall P50 降低约 50.4%，相对相同筛选算法的 CPU 分支实现降低 25.9%。与原版相比，wall P99 升高约 37.3%，因为回退仍需付出筛选和完整投影两部分耗时。4.7% 的回退比例接近 P95 分界，IF 方案三轮的 wall P95 在 0.818–1.706 ms 之间，不能据此承诺稳定的服务 P95 收益。本地归档保存了逐轮统计与回退输入索引，原始逐样本 JSON 的 Colab 运行时路径见归档。 [T4 实验数据](artifacts/lm_head_screen_20261118/graph_fallback_t4_20261126.json)

固定 vLLM 版本的 `run_fullgraph` 回放用于模型前向，LM head 位于其后独立的 `sample_tokens → sample → compute_sample_logits` 调用链。因此服务接入应把单行贪心路径作为独立采样图验证，并在选路时排除需要完整 logits 的请求。独立 benchmark 无法衡量采样图接入后的服务 TPOT。 [模型前向 CUDA Graph](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/v1/worker/gpu/model_runner.py#L2097) · [采样路径](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/v1/worker/gpu/model_runner.py#L2246)

```bash
python cloud/make_lm_head_screen_reduce_colab.py --graph-fallback \
  --output dist/lm_head_graph_fallback_colab.py
python benchmarks/bench_lm_head_graph_fallback.py --probe-only
```

### vLLM 服务验证

在固定版本 MRV2 的 `sample` 中接入独立 CUDA Graph。仅对单请求、单 token、无 Prefill 的贪心步启用。请求需使用默认 logits 处理方式，且无 grammar、logprobs、采样 mask 或 trace replay。服务回退直接调用原版 `compute_sample_logits` 和 vLLM 贪心采样。每次 replay 后把 token 复制到独立输出张量，供异步响应读取。

实验使用隔离的 Python overlay。A1、B、A2 均关闭 cuBLAS FP16 reduced-precision reduction，只有 B 启用条件图。使用 Tesla T4、vLLM `be09292f0`、PyTorch 2.14.0+cu130、Triton 3.8.0、512 MiB KV cache，单路流式请求连续完成后再提交下一条。两组每臂各 24 条，每条固定生成 64 个 token。性能指标来自未开启 profiler 的请求。

| 工作负载 | TPOT P50 A1 → B → A2（ms） | B 对两基线均值 | TPOT P95 A1 → B → A2（ms） | B 输出吞吐 |
|---|---:|---:|---:|---:|
| 自然提示词 | 5.500 → 4.829 → 5.642 | −13.32% | 5.533 → 4.871 → 5.670 | 186.67 tok/s（+14.32%） |
| 固定 128 token 输入 | 5.578 → 4.875 → 5.714 | −13.66% | 5.603 → 4.928 → 5.736 | 185.12 tok/s（+14.08%） |

两组 A1/A2 的 TPOT P50 基线漂移分别为 2.54% 和 2.40%。144 条计时请求的 token 序列逐条对齐，48 组对应请求在三臂均一致。另取 128 输入、9 输出的请求采 trace。B 的 8 个 Decode 步各录得一次图内 INT8 扫描，全词表 cuBLAS 调用由 A1/A2 的各 9 次降至 B 的 2 次。结合保护条件，这对应 Prefill 的原版投影和 1 次 Decode 回退。需要 top-5 logprobs 的同一请求在三臂均有 9 次 cuBLAS 调用、0 次 INT8 扫描，9 步的 token ID 与每步返回的 logprobs 全部相等。安装目录中的 runner 和 Qwen 源码校验通过。

当前 TPOT P95 是**每条请求平均 TPOT**的跨请求分位，独立实验中的单步回退尾部仍然存在。适用证据覆盖该模型、设备和单路无过滤贪心 Decode。INT8 权重及元数据额外占用约 131.57 MiB，图和临时张量还有额外工作区，服务显存峰值未单独计量。逐请求明细与 trace 的 ZIP 保存在 Colab 运行时，本地归档包含实测汇总和原始路径。 [T4 服务 A/B/A 数据](artifacts/lm_head_screen_20261118/graph_serving_t4_20261126.json)

```bash
python cloud/make_lm_head_graph_serving_colab.py \
  --output dist/lm_head_graph_serving_colab.py
```

### 连续批处理下的适用范围

在同一 T4 和 vLLM 版本上完成 A1 → B → A2 对照。每臂以 1、2、4 路闭环并发分别发送同样的 24 条请求，请求固定为 128 输入 token 和 64 输出 token，共 216 条计时请求。三臂的模型前向均可回放 CUDA Graph，捕获 batch size 1–4。另为每臂、每个并发度采一轮 17 输出 token 的 trace。计时与 trace 分开采集，短 trace 只用于验证实际 batch 宽度和选路。

| 并发 | TPOT P50 A1 → B → A2（ms） | B 对两基线均值 | B 输出吞吐 | 单 token 流式间隔 P99 A1 → B → A2（ms） | B trace 的筛选调用 / 纯 Decode 步 |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.589 → 4.870 → 5.702 | −13.75% | 186.88 tok/s（+15.16%） | 7.71 → 6.82 → 8.00 | 16/16 |
| 2 | 5.451 → 5.494 → 5.535 | +0.03% | 296.88 tok/s（−1.67%） | 7.90 → 8.38 → 8.24 | 1/16 |
| 4 | 5.646 → 5.654 → 5.737 | −0.66% | 590.49 tok/s（+0.09%） | 7.76 → 7.94 → 7.53 | 0/16 |

双路的 trace 有 15 步同时解码两行，末尾有 1 步解码一行。四路的 trace 有 15 步解码四行、1 步解码三行。17 次 INT8 筛选均来自单行纯 Decode，三臂都观测到多行模型前向的 CUDA Graph 回放。连续批处理使符合单行保护条件的步数锐减，单路收益无法推广到这两组并发。双路 B 的 TTFT P50 为 80.83 ms，高于两次基线的 71.53 和 67.61 ms。单次 A/B/A 提供了复测信号，尚无法将这项差异归因到选路。本表的 P99 是客户端 SSE 到达间隔，排除了相邻任一侧合并多个 token 的间隔，四路 B 共排除 1 个。

三臂有 71/72 组对应请求的完整 token 序列逐条一致。双路中一条请求的 A1 和 A2 已出现差异。对两次基线一致的 71 组请求，B 无新增差异。固定安装目录源码 SHA256 校验通过。

A1 原始 trace 中，宽度为 1、2、4 的纯 Decode 步分别有 16、15、15 个样本，每步采样阶段均有一条匹配的输出投影 kernel。宽度为 1 时为 `gemvx`，中位 1.332 ms。宽度为 2、4 时切换到同一类 Turing WMMA GEMM，中位分别为 1.117 ms 和 1.132 ms。同一批样本的模型前向 GPU kernel 累计时间中位分别为 4.089、4.227、4.424 ms。这些是短 trace 的 kernel 时间，未包含 GPU 空隙和 CPU 开销。多行 INT8 原型需要与**实测的多行 GEMM** 对照，因为原版多行投影只发一个 kernel。

首次解析把筛选 kernel 与 `execute_model` 的 GPU annotation 直接比较，遗漏了其后独立执行的 `sample_tokens`。复核通过 Kineto correlation ID 将 GPU 筛选 kernel 对齐到 CPU 端的 `cudaGraphLaunch`，再关联同一 worker 线程上一轮已结束的模型前向。九份原始 trace 全部复核，计时数据沿用原始记录。 [实测数据、归档路径及校验值](artifacts/lm_head_screen_20261118/graph_concurrency_t4_20261129.json)

```bash
python cloud/make_lm_head_graph_serving_colab.py --concurrency \
  --output dist/lm_head_graph_concurrency_colab.py
```

### 多行 LM Head 共享权重扫描

用同一份 Qwen 快照的 128 个真实 Decode hidden states，按步把不同提示词的激活组合成双行和四行输入。每个词表 tile 只加载一份 INT8 权重，逐行认证 token ID。只要有一行未通过认证，CUDA Graph IF 就重放整批原版 FP16 GEMM 和 argmax，保持原 GEMM 的批形状和数值路径。验证同时检查已认证 ID、条件分支是否实际执行，以及完整回放结果。全零并列、单行不确定、重复输入和回放顺序用例均通过。双行共有 59/64 批直接通过认证，四行共有 27/32 批。两种批形状均为 123/128 行通过认证。

T4 上原型的 `tl.dot` 写法生成了 528 条 FP32 FMA 静态 PTX 指令，未生成 MMA 指令。64 行词表 tile 的编译结果为 255 个寄存器和 60 个 spill，GPU trace 中权重扫描就用了 7.081–7.235 ms。换成一次读权重、逐行乘加归约的 SIMT kernel，16 行词表 tile 下没有 spill，双行和四行的扫描中位降到 0.583 ms 和 1.072 ms。32 行 tile 又出现 94/138 个 spill，且对应扫描时间升到 1.781/3.998 ms。观察范围是这组 kernel 和 T4 的 Triton 3.8.0 编译结果。

下表统计三轮 CUDA Event 计时的中位数。完整 GPU 路径包括上下界筛选、认证、条件判断和各样本实际触发的整批回退。尾延迟取每轮跨输入的 P95，单位 ms。

| 实际批大小 | 筛选写法与词表 tile | FP16 P50 / P95 | 完整路径 P50 / P95 |
|---:|---|---:|---:|
| 2 | `tl.dot`，64 | 1.153 / 1.159 | 7.460 / 8.605 |
| 2 | SIMT，16 | 1.147 / 1.155 | **0.886** / 2.011 |
| 4 | `tl.dot`，64 | 1.175 / 1.187 | 7.763 / 9.040 |
| 4 | SIMT，16 | 1.170 / 1.182 | 1.464 / 2.636 |

双行 SIMT 的 P50 降低 22.7%，P95 上升 74.1%。每次回退先支付筛选时间，再支付完整 FP16 GEMM，双行实测整批回退率为 7.8%，已落进 P95。四行的常态成本已经超过原版 GEMM，整批回退率也升至 15.6%。本轮没有将多行原型接入 vLLM。双行可继续研究如何缩短未认证批的回退，四行仍需进一步降低扫描和精算成本才值得接入。 [逐轮实测、编译指标与原始归档](artifacts/lm_head_screen_20261118/batch_screen_t4_20261129.json)

RTX 3050 Ti 的本机环境验证了 128 行真实激活上的认证结果。`tl.dot` 的 32 行 tile 在本机仅筛选 P50 为 0.981/1.197 ms，双行/四行 FP16 基线约为 1.496/1.504 ms。这个环境缺少 CUDA Graph IF，且 CUPTI 未初始化，因此本机数据只包含 CUDA Event 计时和已认证 token ID，对 T4 的生产路径及回退开销以 T4 实测为准。

```bash
python cloud/make_lm_head_screen_reduce_colab.py --batch-screen \
  --output dist/lm_head_batch_profile_colab.py
```

### 双行回退与尾延迟

在 T4 上将同 8 条提示词的采样扩展到每条 32 个 Decode 步，共 256 个激活。每种配置测三轮，仍使用 16 词表行的 SIMT 扫描。逐个重算严格认证回退样本的原版 FP16 分数，并用 FP64 点积和既有误差余量检查分数区间。双行 12 个回退样本的原版最高分均未打平。重新计算的舍入区间有 10 例仍允许竞争者获胜，另 2 例的上界恰好碰到候选下界，且竞争者 token ID 更大，因此可以利用 argmax 的最小 ID 规则认证。

第一项修改在分块归约时同时保存竞争者上界和最小 ID。候选下界等于竞争者上界时，只有候选 ID 更小才能通过。第二项修改仅在精算阶段，对 FP16 乘积使用 `0.0002001 × Σ|xᵢwᵢ| + 10⁻¹² × 1.0001‖x‖₂` 作为误差范围。与用向量 L2 范数乘积估计绝对乘积和相比，这利用了实际输入的逐项乘积，保留了原累加误差量级和额外的 FP32 归约余量。每批只要有一行仍未认证，就回退到同批大小的原版 FP16 GEMM。

| 双行方案 | 回退批次 | P50（ms） | P95（ms） | P99（ms） |
|---|---:|---:|---:|---:|
| 原版 FP16 GEMM + argmax | — | 1.147 | 1.156 | 1.166 |
| 严格认证 | 12/128 | 0.866 | 2.013 | 2.034 |
| 并列感知 | 10/128 | 1.011 | 2.158 | 2.186 |
| 并列感知 + 绝对乘积界 | 5/128 | 1.098 | 1.137 | 2.258 |

表中各指标为三轮中位数，原版取绝对乘积界实验的同轮对照。新方案相对严格认证减少 7 次整批回退，P95 下降 43.5%，相对原版 FP16 的 P95 优势约 1.7%，且逐轮对照只有 2/3 轮领先。后 16 步的 P95 三轮均领先，前 16 步有一轮落后。后半为同一提示词的后续 Decode 步，未覆盖独立提示词。P99 仍落在回退样本中，回退批次中位 2.226 ms。四行仍有 5/64 批回退，P50/P95 分别为 1.869/3.024 ms，高于原版 1.165/1.174 ms。

两种批宽的认证结果和完整 Graph IF 回放均与原版逐 token 匹配。额外覆盖同 tile 和跨 tile 的同分对手、编号更小的对手、更高分以及非有限输入范数。此次结论来自独立算子实验，双行 P99 和四行常态耗时都需要进一步优化才值得接入 vLLM。 [逐轮结果与回退诊断 JSON](artifacts/lm_head_screen_20261118/batch_tail_t4_20261129.json)

```bash
python cloud/make_lm_head_screen_reduce_colab.py --batch-tail \
  --output dist/lm_head_batch_tail_colab.py
```

### 窄投影回退与打包归约对照

上轮双行的 5 个剩余回退样本各有一个可能胜过原版赢家的对手。直接收集两列对应的 FP16 权重并执行小 GEMM，在 T4 上初步的 330 个近分差样本全部匹配。为了检验半精度舍入的边缘情况，固定原版双行批形状，用这 5 个真实激活各构造 512 个扰动。每次在 FP64 中把两列的分数约束到附近的 FP16 舍入中点，再把激活转回 FP16。2560 个样本的原版赢家都在两列内，其中 **13 个窄投影选错 token**。例如 token 576 和 5692 的原版 FP16 分数都是 19.015625，argmax 选 576。把词表宽度缩到 2 后，两列分数成为 19.015625 和 19.03125，argmax 改选 5692。RTX 3050 Ti 的初步近分差实验也找到一例同类结果。这是边界测试，差异比例不能外推为服务请求的错误率。

另外把块内 FP16 上下界和反向局部 token ID 打包成整数，尝试用一次取最大值代替取最大分数再选择最小 ID。所有 65,536 种 FP16 编码通过本地 GPU 的排序及解码检查，覆盖正负零、无穷和 NaN。T4 的 A1 → B → A2 对 256 个真实激活给出相同的认证决策，并通过原版 token ID 对照。每臂三轮。下表取轮中位数，单位 ms。

| 观测 | A1 分开归约 | B 打包归约 | A2 分开归约 |
|---|---:|---:|---:|
| 双行完整路径 P50 | 1.044 | 1.131 | 1.078 |
| 双行完整路径 P95 | 1.081 | 1.171 | 1.119 |
| 双行完整路径 P99 | 2.218 | 2.278 | 2.238 |
| 双行精算 kernel 中位时间 | 0.375 | 0.413 | 0.390 |
| 四行完整路径 P50 | 1.812 | 1.943 | 1.856 |

增加分数编码并合并块内归约后，双行精算 kernel 耗时由 0.375/0.390 ms 升至 0.413 ms。打包在当前实现中没有带来性能收益。窄投影会改变原版贪心输出，无法作为这版方案的等价回退。保留分开归约和整批 FP16 回退为实验对照。 [A/B/A 数据和舍入反例](artifacts/lm_head_screen_20261118/batch_narrow_packed_t4_20261129.json)

```bash
python cloud/make_lm_head_screen_reduce_colab.py --batch-packed \
  --output dist/lm_head_batch_packed_colab.py
python benchmarks/probe_lm_head_narrow_boundary.py --snapshot dist/qwen05b_snapshot \
  --batch-report /path/to/lm_head_batch_screen_t4_B.json \
  --output dist/lm_head_narrow_boundary.json
```

### 多行 Decode 专项验收（2026-11-30）

验收决定是**保留服务中已经验证过的单行贪心快路径，多行继续走原版 FP16 GEMM，实验原型归档**。以下是用仓库里的 T4 逐轮汇总重新核算的决定依据。独立算子计时涵盖输出投影、argmax 和实际触发的回退。服务结果来自单独的连续批处理 A/B/A。

| 范围 | 实验证据 | 结论 |
|---|---|---|
| 单行服务 | 固定负载 P50 TPOT 下降 13.75%，输出吞吐提高 15.16% | 保留有条件的单行快路径 |
| 双行原型 | 收紧界后回退从 12/128 降至 5/128。相对同轮 FP16，P50 为 1.098 vs 1.147 ms，P95 为 1.137 vs 1.156 ms，P99 为 2.258 vs 1.166 ms | 回退仍需先筛选再做完整 FP16，尾延迟约为基线的 1.94 倍 |
| 四行原型 | 收紧界后 P50 为 1.869 vs 1.165 ms，P95 为 3.024 vs 1.174 ms | 原版整批 FP16 在常态和尾部都更快 |
| 两列窄投影 | T4 上 2560 个特意构造的舍入边界样本中有 13 个 token ID 偏差 | 保持原词表宽度和批形状的 FP16 回退语义 |
| 整数打包归约 | 认证决策一致，双行 P99 从 A1/A2 的 2.218/2.238 ms 升至 2.278 ms | 保留分开归约作为原型对照 |

已有的并发服务 A/B/A 使用的是受保护的单行实现。双路和四路的输出吞吐变化分别为 −1.67% 和 +0.09%。双行与四行的候选性能数据来自 8 条提示词生成的 256 个 Decode 激活。这次验收复核的是已归档结果及其计算口径，逐样本的 Colab 路径和校验值见各数据文件。

以后恢复本专项时，以独立提示词上的逐 token 一致、双行 P99 和四行 P50 对照为验收项。候选通过独立算子验收后，再在同一服务配置下测并发 A/B/A。 [服务并发数据](artifacts/lm_head_screen_20261118/graph_concurrency_t4_20261129.json) · [尾延迟数据](artifacts/lm_head_screen_20261118/batch_tail_t4_20261129.json) · [数值反例与归约对照](artifacts/lm_head_screen_20261118/batch_narrow_packed_t4_20261129.json)
