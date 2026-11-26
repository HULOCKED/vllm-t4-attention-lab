# Qwen Decode 的 RoPE 与分页 KV 写入融合

复查 Qwen2.5-0.5B FP16 原版的两个独立 T4 trace。两个 trace 各有 8 个单路 Decode 步，每步 24 次 RoPE 和 24 次 KV 写入。A1 的两个 kernel 合计每步平均 129.24 µs，A2 为 132.73 µs。候选保留已有投影，在一个 Triton kernel 中完成 Q/K 旋转和分页 K/V 写入。Q/K 以 FP32 运算，旋转结果舍入为 FP16 后写入。slot 为负时仍执行位置旋转，跳过 KV 写入。上游文档记录的 RoPE 与 KV 写入融合采用 ROCm/AITER。 [原版 T4 trace](artifacts/gate_up_swiglu_20261119/t4_serving_aba.zip) · [vLLM 融合文档](https://docs.vllm.ai/en/stable/design/fusions/) · [CUDA RoPE 源码](https://github.com/vllm-project/vllm/blob/main/csrc/pos_encoding_kernels.cu)

## T4 原生算子对照

固定 vLLM wheel `be09292f0`、PyTorch 2.14.0+cu130、Triton 3.8.0。连续 NHD cache 形状为 `[8,16,2,64]`。对照直接调用 wheel 的 `rotary_embedding` 和 `reshape_and_cache_flash`。1、3、8 个 token 共 7 组输入，分别测 4 与 8 warps。14 个对照均逐位一致，覆盖了 QKV、写入后的整个 K/V cache、负 slot 和页边界。计时为同一 CUDA Graph 上 24 组单 token 操作，9 轮交错测量取中位数。

| 路径 | 每 24 层算子组合的延迟 | 相对原生两次启动的降幅 |
|---|---:|---:|
| vLLM 两个 CUDA kernel | 179.05 µs | |
| Triton 融合，4 warps | 79.75 µs | 55.46% |
| Triton 融合，8 warps | 81.90 µs | 54.26% |

首三个测量轮次比后续多数轮次慢，两个路径均保留了所有样本。以上为独立的算子微基准。服务上的逐 token 输出和 TPOT 需要用完整链路验证。 [T4 原始数据](artifacts/rope_kv_decode_20261121/t4_dense_native.json)

## 实际 cache 步幅与 CUDA Graph 重放

位置寻址按 `slot // 16` 找页，再用 `slot % 16` 找页内位置。K/V 分别使用各自的页、slot、head 步幅。此前 T4 服务记录中的 K/V 步幅为 `(4096,256,128,1)`。这一布局在本机通过共享存储的 K/V 视图复现，并与 PyTorch 参考逐位对照。测试把同一张已捕获的 CUDA Graph 用于不同 position 和 slot，包含 15→16 的跨页切换、末尾 slot 和负 slot。每次比较整个 K/V cache，以检查目标槽与其他缓存位置。 [实际服务布局](t4_attention_e2e_aba_20261030_summary.md#correctness-and-actual-path-evidence)

| RTX 3050 Ti 的 cache 步幅 | eager 逐位对照 | 同一张 Graph 动态重放 | 两阶段 Triton | 融合 4 warps |
|---|---:|---:|---:|---:|
| `(2048,128,64,1)` | 14/14 | 4/4 | 61.08 µs | 42.66 µs |
| `(4096,256,128,1)` | 14/14 | 4/4 | 61.22 µs | 41.67 µs |

交错布局在独立微基准中节省 19.54 µs。此表使用 RTX 3050 Ti 和两阶段 Triton 对照。 [本机连续布局](artifacts/rope_kv_decode_20261121/local_dense.json) · [本机交错布局](artifacts/rope_kv_decode_20261121/local_interleaved.json)

## 复现

```bash
python benchmarks/bench_rope_kv_decode.py --layout interleaved --output dist/rope_kv_interleaved.json
python cloud/make_rope_kv_decode_colab.py --output dist/rope_kv_decode_colab.py
```

Colab 入口依次运行两个 cache 布局并打印 JSON。已安装固定版本 vLLM 时，微基准可添加 `--native-vllm --triton-cache` 直接比较 CUDA RoPE 与 Triton Attention 实际使用的 KV 写入。

## 2026-11-22 · 真模型回归与服务接入

RTX 3050 Ti 运行实际 Qwen2.5-0.5B FP16 权重，使用上一轮服务负载中的 4 条自然提示词和 4 条固定 128 token 提示词。每条提示词先跑一次相同的 Transformers Prefill，再把这份 K/V 拷贝到两套交错分页缓存。两条 Decode 路径分别使用两次 Triton 启动与一次融合启动，其余投影、MLP 和 SDPA 使用相同模型与算子。每条请求连续回放 32 步，比较完整词表 logits、greedy token 和请求结束时的整个 K/V cache。**256 步的三项对照全部逐位一致。** 交错顺序测四轮，按 CUDA event 计时，包含每步 24 层和 LM head。合并 32 个时间样本后的中位耗时从 **7,368.03 降至 7,345.63 µs/token**，节省 22.40 µs，约 0.30%。此计时范围为本机整模型 CUDA Graph。 [原始数据](artifacts/rope_kv_decode_20261121/local_qwen_decode.json)

服务实验以精确提交 `be09292f0` 为基线。核对了 Qwen2、RoPE、ForwardContext、Triton 后端和原生 KV 写入源码的校验值。只对 FP16、单 token、FULL CUDA Graph、页长 16 的 Qwen Decode 启用融合。融合后按 pinned Attention 的调用约定传入空 K/V，由 Triton Attention 从分页缓存读出已更新的 K/V。候选保留原 gate/up 投影。离线重放了原有 T4 trace，分析器接受 A1、A2，并拒绝已替换 gate/up 的旧候选。两次 A 的 RoPE 与 KV 写入中位开销分别为 128.72 和 127.74 µs/Decode 步。 [固定版本 Attention](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/model_executor/layers/attention/attention.py) · [固定版本 Triton 后端](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/v1/attention/backends/triton_attn.py)

T4 入口先用同一 wheel 的 CUDA RoPE 和 Triton KV 写入验证两种缓存布局，再跑 144 请求 A/B/A。报告逐请求比较完整 token 序列，并检查每个诊断 Decode 步是否有 24 个融合核、原生 gate/up 是否保留，以及 128 token Prefill 是否走原生路径。

本机服务适配器测试用模拟 ForwardContext 驱动真实 CUDA Graph，覆盖了槽 15、16、负槽和多 token 回退。另用固定提交的 Triton 写入函数做交错缓存对照。两条路径输出逐位一致，24 层独立组合的 CUDA Graph 中位耗时为 67.01 和 47.81 µs。此处的两阶段对照使用本项目的 RoPE kernel 加 pinned Triton 写入函数。

```bash
python benchmarks/check_rope_kv_qwen.py --snapshot dist/qwen05b_snapshot \
  --workload results/artifacts/decode_lookup_20261118/lookup_workload.json \
  --output dist/rope_kv_qwen_local.json
python cloud/make_rope_kv_decode_colab.py --serving --output dist/rope_kv_serving_colab.py
```

## T4 使用服务同款 KV 写入的复测

这次的对照为 CUDA RoPE 加 `triton_reshape_and_cache_flash`。连续和交错 cache 的 14 组逐位检查和 4 组动态 CUDA Graph 重放均通过，比较覆盖 QKV 及完整的 K/V cache。

| Cache 布局 | 原生两阶段 | 融合 4 warps | 融合 8 warps |
|---|---:|---:|---:|
| 连续 | 192.12 µs | 100.93 µs | 102.76 µs |
| 交错 | 191.61 µs | 103.53 µs | 100.52 µs |

每个数字为 24 层算子组合的中位延迟。部分轮次三条路径同时变快，表中保留全部样本。 [连续布局数据](artifacts/rope_kv_decode_20261121/t4_native_triton_dense.json) · [交错布局数据](artifacts/rope_kv_decode_20261121/t4_native_triton_interleaved.json)

第一次 T4 服务运行完成 A1 和 B 各 48 个请求。两个 arm 的 8 个诊断步都执行了 24 次原生 RoPE 和 24 次原生 KV 写入，融合 kernel 调用数为 0。B 的输出与 A1 一致，实验在激活检查处中止，A2 未执行。该轮服务耗时只能作为回退诊断，无法估计融合对 TPOT 的影响。 [服务回退数据](artifacts/rope_kv_decode_20261121/t4_serving_fallback.json)

A1 的诊断步中位跨度为 4,089.79 µs，RoPE 加 KV 写入占 126.05 µs，各步内占比的中位数为 3.09%。交错布局微基准按同轮配对计算，4 warps 将这段耗时降低 45.94%。若该比例能转移到服务、且其余 GPU 工作及间隔保持相同，预期可节省约 58 µs/步，约为原 Decode GPU 跨度的 1.4%。这一估算也与端到端计时的量级有关，A1 的自然提示词 TPOT P50 为 5.51 ms/token，58 µs 约占 1.05%。A/B/A 应同时比较目标 kernel 耗时和 TPOT，用两次基线的差异判断端到端变化是否超出波动。 [微基准逐轮数据](artifacts/rope_kv_decode_20261121/t4_native_triton_interleaved.json) · [原版服务 trace 摘要](artifacts/rope_kv_decode_20261121/t4_serving_fallback.json)

固定版本 GPU Model Runner V2 在外层 CUDA Graph 捕获中向模型传入 `CUDAGraphMode.NONE`。原条件要求 `FULL`，因此会在这条捕获路径上回退。适配器改为查询当前 CUDA stream 的捕获状态，并继续检查后端、单 token、FP16 和 KV cache 布局。固定版本也允许同一层的相邻 KV 页之间插入其他层的页，因此步幅约束按页内布局与页之间不重叠来判断。RTX 3050 Ti 上用模拟 ForwardContext 驱动真实 CUDA Graph，通过 4 组捕获及 12 次逐位重放，覆盖紧凑和跨层间隔的 cache、页边界、负 slot 及多 token 回退。T4 服务端的修复效果等待一次只启动 B 的激活检查。 [固定版本 CUDA Graph 源码](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/v1/worker/gpu/cudagraph_utils.py) · [固定版本 KV cache 视图](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/v1/kv_cache_interface.py)

```bash
python cloud/make_rope_kv_decode_colab.py --serving --activation-probe \
  --output dist/rope_kv_activation_probe_colab.py
```

激活检查跳过微基准，启动一个候选服务，预热后采集一个 128 token 输入、9 token 输出的请求。通过标准为 8 个 CUDA Graph Decode 步均各执行 24 次融合 kernel，保留全部原生 gate/up 投影，并在 trace 中确认没有 eager Prefill 融合。完整输出回归和 TPOT 测量仍使用 A/B/A。
