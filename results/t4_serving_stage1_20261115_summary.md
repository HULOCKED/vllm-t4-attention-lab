# T4 上的 vLLM 流式推理基线

2026-11-15 UTC，Colab Tesla T4 / SM75，Qwen2.5-0.5B-Instruct，FP16。vLLM 官方 wheel `be09292f0904ae594c5eeca401a926baefb90be5`，PyTorch `2.14.0+cu130`、Triton `3.8.0`、Transformers `5.22.2`。使用原版 `TRITON_ATTN`，Chunked Prefill 开启，批次 token 预算 2048，Prefix Caching 关闭。旧固定 wheel 实验使用 Transformers `5.22.1`。本次整轮共享同一环境，跨日期数值只作上下文参考。设计与复现命令见 [第一阶段说明](../docs/serving_stage1.md)。

## 无 Profiler 的三轮计时

每轮每种负载 16 个正式请求，四组共 192 个请求。各轮 token 数、生成终止原因和指标复算均通过审计。下表为各轮 P50 的中位数，吞吐为三轮吞吐的中位数。混合组按长短形状报告延迟，吞吐按整组报告。

| Workload | 输入 / 输出 token | TTFT P50，ms | TPOT P50，ms/token | 输出吞吐，token/s |
|---|---:|---:|---:|---:|
| 长输入，并发 1 | 1536 / 1 | 231.06 | — | 4.30 |
| 短生成，并发 1 | 128 / 64 | 31.10 | 5.76 | 160.88 |
| 短生成，并发 4 | 128 / 64 | 55.76 | 5.74 | 594.24 |
| 混合并发 4，短请求 | 128 / 64 | 56.87 | 9.52 | 343.10（整组） |
| 混合并发 4，长请求 | 1536 / 1 | 263.39 | — | 同上 |

- 纯短请求把并发从 1 提到 4，输出吞吐约为 3.69 倍，TPOT P50 接近。并发 4 的 TTFT P50 跨轮为 55.54–71.72 ms，并发 1 为 30.95–36.42 ms。
- 混跑后，短请求的 TPOT P50 三轮为 9.42、9.52、9.75 ms，同并发纯短组为 5.74、5.72、5.80 ms。混跑三轮各自最大的单次出 token 等待分别为 214.04、215.77、225.07 ms，纯短并发 4 为 9.28、9.54、9.06 ms。两组典型的单次出 token 间隔仍接近 5.8 ms。少量长停顿可以拉高请求的平均逐 token 时间，同时对所有间隔的中位数影响很小。
- 单请求长输入的服务端 Prefill 平均耗时跨轮为 223.25–230.54 ms，队列均值 0.021–0.023 ms。混合轮队列均值为 0.016–0.021 ms。`request_queue_time_seconds` 的初始队列指标与已经开始生成的请求在 token 之间的等待属于不同阶段。

## 独立 CPU/GPU Profiling

以下为短采样中的 rank0 GPU 事件，从首个活动到最后一个活动，覆盖率取时间区间并集。每组还记录了 API 前端 CPU trace。诊断组带 Profiler，时延和正式 HTTP 基线分别解读。

| 诊断负载 | GPU 事件跨度，ms | 事件覆盖率 | 无 GPU 事件的空档，ms | 最大单个空档，ms | Kernel 数 |
|---|---:|---:|---:|---:|---:|
| 单条 1536 / 1 | 227.22 | 98.02% | 4.50 | 1.07 | 287 |
| 单条 128 / 64 | 417.05 | 90.10% | 41.28 | 0.92 | 19,656 |
| 1 条 1536 / 1 + 3 条 128 / 64 | 772.87 | 97.87% | 16.45 | 0.91 | 19,984 |

长输入采样中，`kernel_unified_attention` 的累计时长为 185.01 ms；Decode 单条采样的前三项为 cuBLAS GEMV 内核。混合采样中最长的 CPU `cudaEventSynchronize` 调用为 319.48 ms，其中 319.14 ms 与已记录的 GPU 活动重叠。它体现了主机等待 GPU 完成计算，空档要另沿 GPU 事件轨核对。事件覆盖率的定义与 SM 利用率不同。

```text
客户端观察（示意）
纯短请求  token ─ 约 6 ms ─ token ─ 约 6 ms ─ token
混跑时    token ────────── 214–225 ms ────────── token

独立混跑 trace（不同采样请求）
GPU 活动  [kernel][kernel][kernel] · [kernel][kernel] …
```

现有证据把排查重点放在混跑中的服务节奏。假设是长 Prefill 被调度进某个 Decode 步，延长了同一批次的执行，令在跑的短请求晚收到下一个 token。当前混合基线和纯短基线的长短组成不同，Profiler 又在独立请求上运行，因此仍需把**同一轮**的长请求注入时点、调度器的每请求 token 数、GPU 运行区间、短请求相邻 token 时点串起来。若出现长等待且 GPU 同时跑长 Prefill，再测分块如何影响 Decode 尾延迟，并量出长请求 TTFT 和总吞吐的代价。

## 本地时间对齐

把每条请求的 `started_ms` 加到相对 token 时间，统一到各轮客户端的时钟。用 50 ms 筛出明显长于纯短组的流式间隔，三轮混跑共 26 次（8、9、9），纯短并发 4 共 0 次。26 次全部与某条 1536-token 请求从发送到收到首 token 的区间重叠，停顿结束与那条长请求首 token 的到达时间最多相差 **1.20 ms**。这个区间是长请求的客户端 TTFT，包含排队和响应路径，不能直接当作 GPU Prefill 区间。

例如第三轮，时间从该轮 Benchmark 开始计。短请求 #3 在 310.92 ms 后停顿约 225.07 ms，它和长请求 #4 几乎同时交付 token。

```text
长请求 #4   280.26 发出 ─────────────────────── 536.34 首 token
短请求 #3       310.92 第 4 个 token ───────── 535.98 第 5 个 token
```

再核对独立 Profiling 的 `execute_context_*_generation_*`。vLLM 用这类标签记录每步的 context / generation 请求数及 token 数。混跑采样中，包含 1536-token 长请求的 1792-token context 步带 0 条 Decode。采样还观察到 1 个 128-token context 和 2 条 Decode 同步执行的步，GPU 注解跨度约 9.88 ms。后续纯 3 条 Decode 的 GPU 注解跨度 P50 为 4.78 ms。该次采样未出现 50 ms 以上的客户端出 token 间隔。它证明短 Prefill 可以与正在生成的请求同批执行；正式轮的长停顿还需要对应的调度与 GPU 证据。 [vLLM GPU Worker 的步注解源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu_worker.py)

## 下一轮对照

建议先做固定到达时点实验。两组都先发相同的三条 128 / 64，等它们各收到 8 个输出 token。对照组继续生成，实验组在这个阶段注入一条固定的 1536 / 1。重复记录每条短请求跨注入时点的等待，单独采少量带 Scheduler 步注解的 trace。用无注入组衡量纯 Decode 的自然波动。

## 证据位置

- [本地原始包](artifacts/serving_stage1_20261115/evidence.zip)，2,190,599 字节，SHA256 `7d9629026d9b92c56783335ca245c561b129d0d4b84296997ae12f3d65306a48`，与 Colab 下载前的值一致。
- [本地审计](artifacts/serving_stage1_20261115/audit.json) 验证了 52 个成员，复算全部请求的指标并解析三组 GPU trace，结果为 `PASS`。`stream_gap_overlap` 字段保存客户端时间对齐，`gpu_step_annotation_spans` 字段保存 GPU 步注解摘要。
