# 第一阶段：从 HTTP 请求到 CPU / GPU 时间线

本阶段承接原项目提交 `cda611d`。旧 Triton 策略的正确性、单算子和 HTTP A/B/A 已归档。旧实验并发为 1、非流式、每请求只生成 1 个 token，提供原版与 2-warps 的端到端比较。新的问题是持续 Decode 和多个请求共用 GPU 时，时间分别花在请求队列、CPU 提交和 GPU 执行的哪里。

正式 T4 系统基线已完成，见 [2026-11-15 采集结果与瓶颈假设](../results/t4_serving_stage1_20261115_summary.md)。

## 先看一份已有 GPU trace

下表从 [固定 wheel A/B/A 原始归档](../results/artifacts/attention_upstream_e2e_20261103/evidence.zip)中的三份 **q964、1 个输出 token** 的 PyTorch Profiler trace 重算。时间从首个记录的 GPU 活动起点到最后一个记录的 GPU 活动终点。GPU 活动按时间区间取并集，避免多个 stream 的重叠部分重复计时。

| 已有阶段 | GPU 活动跨度 | GPU 事件覆盖率 | 事件之间的空档 | Attention kernel 时长之和 |
|---|---:|---:|---:|---:|
| A1 原版 | 101.96 ms | 93.84% | 6.28 ms | 70.45 ms |
| B 两个 warps | 74.85 ms | 94.05% | 4.45 ms | 44.70 ms |
| A2 还原 | 101.99 ms | 94.77% | 5.33 ms | 71.29 ms |

三个阶段各记录 303 次 kernel。A1 的 `cudaEventSynchronize` CPU 区间约 61.35 ms，与已记录 GPU 活动重叠约 60.97 ms。**CPU 在等待 GPU 完成，GPU 在此期间大多仍在执行。** A1 最大的两个无 GPU 事件空档各约 1.24 ms，与主机侧 launch API 有时间重叠。要判断关联是否因果，需要在无 profiler 的基线和代表性短 capture 中交叉检查，再追对应 CPU 调用和 GPU stream 依赖。

```text
示意，按时间从左向右

CPU        │ cudaEventSynchronize：这一段 CPU 等待 GPU 完成       │
GPU           [kernel][kernel][kernel]  间隙  [kernel][kernel]
               └────── CPU 等待和 GPU 执行可同时发生 ───────┘
```

这里的事件覆盖率描述 trace 里有没有记录 GPU 活动。SM 利用率需要硬件计数器另测。旧 trace 只有 Prefill 为主的单请求窗口，系统主线需要新的 Decode 与混合负载数据。

## 实验矩阵

首轮沿用 Colab Tesla T4、Qwen2.5-0.5B-Instruct 固定 revision、vLLM 官方固定 commit `be09292f0` wheel、FP16、`TRITON_ATTN`、默认为原版 Attention。显式设定 Chunked Prefill 开启、Prefix Caching 关闭、最大模型长度 2048、最大批次 token 预算 2048、最大序列数 8。采集实际 GPU 型号、版本、完整依赖、命令和上游 Attention 源码哈希。项目本地 3050 Ti 的 WSL 环境可见 CUDA，当前未安装 vLLM；先用兼容旧实验的平台建立系统层对照。

| Workload | 输入 / 输出 token | 并发上限 | 主要观察 |
|---|---|---:|---|
| `prefill_c1` | 1536 / 1 | 1 | 长输入的 TTFT、服务端 Prefill 耗时 |
| `decode_c1` | 128 / 64 | 1 | 单条生成的 TPOT、Decode 时间线 |
| `decode_c4` | 128 / 64 | 4 | 同一输入输出长度下，组批如何影响吞吐和逐 token 延迟 |
| `mixed_c4` | 每 4 条中 1 条 1536 / 1，3 条 128 / 64 | 4 | 短生成和长 Prefill 共用 GPU 时，分别观察两种形状的延迟 |

客户端保存固定 seed 生成的全部输入 token ID，固定 greedy sampling 和输出长度。每组 16 条，每轮交错组别顺序，跑 3 轮。客户端有空位就补请求，属于闭环负载，同一并发上限下发送速率由服务速度决定。`mixed_c4` 与 `decode_c4` 的短请求组成不同，只能筛查混跑下的干扰线索。若有明显 TPOT 尾延迟，下一轮需构造同样的 Decode 请求，并控制长 Prefill 插入时点、采集真实 overlap，再定位是否有调度干扰。

正式 Benchmark 在 Profiler 未启动时运行。之后采 `prefill_c1`、`decode_c1`、`mixed_c4` 的少量请求，观察 CPU 提交、同步、GPU kernel 与空档的相对时间。Profiler 下的绝对时间只用于诊断。每组保留 `/metrics` 前后快照，如 `request_queue_time_seconds`、`request_prefill_time_seconds`、`request_decode_time_seconds`；分析器根据直方图的 sum/count 增量算服务端平均值，同时保留观测数。观测数需要结合本轮请求数和指标本身的语义检查。 [vLLM Profiling](https://docs.vllm.ai/en/stable/contributing/profiling/) · [vLLM 指标定义](https://docs.vllm.ai/en/latest/design/metrics/)

## 时间从哪里量

```text
客户端发请求 ──── 收到首个含 token 的事件 ──── 收到最后一个 token ──── SSE DONE
       │<─────── TTFT ───────>│
                              │<──── 用于计算 TPOT 的时间 ────>│
       │<──────────────── 完整 HTTP 流式耗时 ────────────────────────>│
```

- **TTFT** 是客户端发请求到第一个含输出 token ID 的 SSE 事件。包含 HTTP、排队、Prefill 等路径。服务端 Prefill 耗时可从独立的 `request_prefill_time_seconds` 观察。
- **TPOT** 取（最后一个 token 到达时间 − 第一个 token 到达时间）除以（生成 token 数 − 1）。只生成 1 个 token 时记为空。这里使用最后一个含 token 的事件，不把结尾 usage 和 `[DONE]` 传输算入 TPOT。这与可能使用不同结束时间的工具需要按公式对齐。 [vLLM Benchmark 指标说明](https://docs.vllm.ai/en/latest/benchmarking/cli/#understanding-the-latency-metrics)
- **流式间隔**是相邻有 token 的 SSE 事件时间差；额外记录一个事件携带多个 token 的次数。吞吐按成功请求数或输出 token 总数除以整个 Benchmark 窗口。

## 怎么运行

Colab 选 T4。完整预检单元格由下方命令生成，首次会使用项目已有的官方固定 wheel 安装流程。先运行 `smoke`，核对 token 数、连续输出和 rank0 trace。随后在同一个运行时运行正式单元格。两份单元格会各自启动和关闭本轮的 vLLM 服务，输出证据 ZIP 和 SHA256。下载 ZIP 后到本地审计。

```bash
python cloud/make_serving_stage1_colab.py --smoke --output dist/serving_stage1_smoke_colab.py
python cloud/make_serving_stage1_colab.py --output dist/serving_stage1_baseline_colab.py

python scripts/analyze_serving_stage1.py \
  --archive /path/to/stage1_evidence.zip \
  --output dist/serving_stage1_audit.json
```

已有固定 wheel 的 Linux / Colab 也可以直接运行 `python benchmarks/run_serving_stage1.py --output-root /path/to/runs --smoke`，预检通过后去掉 `--smoke`。分析某个单独的 trace 文件时，用 `python scripts/analyze_serving_stage1.py --trace /path/to/rank0.pt.trace.json.gz --output dist/timeline.json`。分析器也支持 `--archive` 搭配 `--member` 读取上述旧 ZIP 中的一份 trace。

## 进入第二阶段之前

先检查四组流式基线的请求全部成功。观察 TTFT、TPOT、吞吐跨轮波动，再把一个重复出现的现象和 CPU/GPU trace、队列或 Prefill/Decode 指标联系起来。若只有旧 trace，当前能成立的结论限于该 Prefill 窗口。候选方向和对照变量由新数据决定。
