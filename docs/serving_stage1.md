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

## Decode 中途注入长 Prefill

T4 配对实验与 GPU 对齐结果见 [2026-11-16 注入实验报告](../results/t4_decode_prefill_injection_20261116.md)。

固定同一 T4、模型、Attention 后端与服务参数。每对实验重放相同的三条 128 输入 / 64 输出 token 的短请求，并随机化两组的先后顺序。等三条流各至少收到 8 个 token 后，实验组再发送一条 1536 输入 / 1 输出 token 的长请求；对照组在达到同一个条件时开始观察原有三条流。

```text
两组      三条短请求 → 三条流都收到第 8 个 token → 观察后续 16 个间隔
实验组                                             ↑ 发送第四条长请求
```

每条短请求比较从发送时点（或对照组达到条件的时点）起，连续 16 个返回 token 对应的**最大出 token 间隔**，含跨越锚点的间隔。每对先按同一请求索引求差，再取三条差值的中位数。正式采集 8 对，另采同样注入流程的 2 份 Profiler trace；短预检缩为 1 对与 1 份 trace。

客户端以单调时钟计延迟，同时采样单调时钟与系统时间的对应关系。对诊断轮用 Kineto 的 `baseTimeNanoseconds` 和事件时间将 GPU 步折算到同一时间轴，记录 1536-token 步是否同时带 Decode、以及该 GPU 步与三条流的最长间隔分别重叠多久。客户端时钟校验失败或没匹配到完整 1536-token 步时，诊断标记为 `inconclusive`。分析时核对每对实际锚点处的 token 序号。 [Kineto trace 时间基准源码](https://github.com/pytorch/kineto/blob/main/libkineto/src/output_json.cpp)

```bash
python cloud/make_serving_stage1_colab.py --inject-probe --output dist/serving_middecode_colab.py
python benchmarks/run_serving_stage1.py --inject-probe --port 8016 --output-root dist/injection
```

## 固定长 Prefill 上限对照

首次 T4 A/B/A 的实测数据见 [2026-11-16 分块实验报告](../results/t4_prefill_chunk_cap_20261116.md)。

在同一运行时按 A1（上限 0）→ B（512）→ A2（0）重启服务。三个阶段均保留 2048 的全批次 token 预算、Chunked Prefill 开启和 Prefix Caching 关闭，只改 `--long-prefill-token-threshold`。512 是首次对照取值，1536-token 注入请求理论上分成 3 块，用 trace 验证实际执行。运行器会把固定 wheel 里实装的 Scheduler 源码收进证据包。 [vLLM Scheduler 实现](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)

每阶段预热两次，然后重放相同的八组请求，单独采一次注入 trace。比较四个量：三条短流最大出 token 间隔的中位数、短流 TPOT 中位数、长流 TTFT，以及整波请求的输出 token 吞吐。吞吐用 193 个输出 token 除以整波耗时，衡量这一固定波次。计算 B 与两个 A 的匹配差，并核对逐 token 输出和 A1/A2 漂移。下方 Colab 命令生成完整运行文件。

```bash
python cloud/make_serving_stage1_colab.py --compare-chunk-cap --output dist/serving_chunk_cap_colab.py
python benchmarks/run_serving_stage1.py --compare-chunk-cap --port 8017 --output-root dist/chunk_cap
```

## 按 KV 前缀工作量分块

首次 T4 原型的结果见 [前缀感知 Scheduler 报告](../results/t4_kv_prefill_policy_20261116.md)。

沿用静态 512 的三组参数，A1 和 A2 用固定 wheel 的原版 Scheduler，B 通过进程私有的 Python overlay 加载小补丁。runner 校验归档中已核对的 Scheduler SHA，只在 running 与 waiting 两处替换局部 Prefill 裁剪逻辑；后续 token、KV 和模型长度的约束仍由原调度路径执行。B 服务日志记录加载路径，证据包保留补丁和源码哈希。

补丁用于本项目的 T4 与短上下文轨迹。仅当启用 Chunked Prefill、静态阈值为 512 且已有请求进入生成时，尚未产生输出的 Prefill 请求才使用新预算。用 `q × p + q × (q + 1) / 2` 估计一个 Prefill 请求的有效 causal query-key 对数，其中 `p` 是已有 KV 的 token 数，`q` 是本步新增的 token 数。它估计每个请求的工作量；多个 Prefill 同时入批时，工作量可叠加。

以静态 512 在前缀为 512 时的 393,472 对作为参考，把等价的无前缀新 token 数向上对齐到 16-token 页，得到 896 和 401,856 对的预算。查询长度向下对齐到 16-token 页。在只有一条 1536-token 注入请求的情况下，局部预算的预测如下，实际调度仍需读 GPU trace。

```text
静态 512     [512, p=0]   [512, p=512]   [512, p=1024]
前缀感知     [896, p=0]   [368, p=896]   [272, p=1264]
```

对比同一注入负载的短流最大间隔、短流 TPOT、长请求 TTFT、整波吞吐和逐 token 一致性。另用单请求纯 Prefill 监测 TTFT 和输出。这个对照允许 SSE 消息合并发送多个 token，保留原消息边界。观测窗覆盖锚点之后至少 16 个返回 token，并在包含第 16 个 token 的消息处结束。最大间隔使用相邻有 token 的消息时点，TPOT 的分母用实际生成 token 数。至少等结果通过输出及 trace 验证后再评估是否扩大到多个长 Prefill 竞争。

```bash
python cloud/make_serving_stage1_colab.py --compare-kv-prefill --output dist/serving_kv_prefill_colab.py
python benchmarks/run_serving_stage1.py --compare-kv-prefill --port 8021 --output-root dist/kv_prefill
```

## 静态基线第 2 个 token 的复测

结果见 [T4 静态基线 token 分歧复测](../results/t4_decode_drift_20261116.md)。

从同一个 seed 20261121 重建三条 128/64 请求，目标为原波次的第三条。固定原版 Scheduler 和静态 512，分别重放目标单独运行、三条同时发送、两条同伴提前 15 ms。原有输出分歧发生在长请求发送前，复测聚焦于第 2 个输出 token。

各条件分别采 12 次普通输出和 12 次带 top-5 logprobs 的输出，交错顺序，避免把记录分数本身引起的执行差异归到组批。仅当首 token 为 315 且 ID 220、279 同在返回候选里时计算两者 logprob 差。三种组批条件各另采一次 GPU trace，记录到目标第 2 个输出事件之前出现的调度步。并发 GPU 步的标签描述整个批次的组成，对单条请求做精确归因需要请求级步标记。 [vLLM Completion 协议](https://docs.vllm.ai/en/stable/api/vllm/entrypoints/openai/completion/protocol/)

```bash
python cloud/make_serving_stage1_colab.py --diagnose-decode-drift --output dist/serving_decode_drift_colab.py
python benchmarks/run_serving_stage1.py --diagnose-decode-drift --port 8025 --output-root dist/decode_drift
```

## 两条长 Prefill 同时竞争

结果见 [双 Prefill T4 对照](../results/t4_kv_multi_prefill_20261116.md)。

沿用前缀感知 A/B/A，唯一的负载变化是在三条短流过门槛后，由两条客户端线程经同一 Barrier 放行，各发送一条不同的 1536/1 请求。每阶段预热并计时八个混合波次。保留两条请求的发送时差与各自 TTFT，统计每波两条长流中更慢的一条。短流仍比较锚点后 16 个输出 token 的最长间隔和整条流 TPOT。每波输出 194 token，整波吞吐按全部流完成计算。

GPU trace 以最早发送和最迟收到长流首 token 的范围对齐。通过 `context_2(...)` 辨认同一步中出现两条 Prefill，通过 `generation_3(3)` 确认三个 Decode 也同批。记录聚合的 Prefill token 和步时长。这个标签只包含批次合计，未提供每条长流各自的前缀和分块长度。

```bash
python cloud/make_serving_stage1_colab.py --compare-kv-prefill --prefill-concurrency 2 --output dist/serving_multi_prefill_colab.py
python benchmarks/run_serving_stage1.py --compare-kv-prefill --prefill-concurrency 2 --port 8026 --output-root dist/multi_prefill
```

## 两条长 Prefill 共享批次工作量

首次真机实验见 [T4 批次共享预算结果](../results/t4_kv_shared_prefill_20261116.md)。

沿用双长负载。A1 和 A2 仍用已经测过的每请求前缀感知策略，B 在其上增加批次预算。三段都使用独立 overlay，证据包校验两份补丁的哈希并从服务日志核对实际加载路径。

B 用 `q × p + q × (q + 1) / 2 + 128 × q` 作为单请求工作量代理，分别反映因果 Attention 对数和随新增 token 增长的其他计算。800,000 是首轮共享预算，128 是启发式权重，单位为模型中的工作量分数。已有 Decode 且估计有多条 Prefill 时，将剩余预算按尚未入批的候选数分摊。原版 Scheduler 成功分配并记录调度 token 后才扣减，若本步发生优先级抢占则返还对应扣减。运行与等待分支使用各自的已计算 token 数。Decode 继续使用原有 token 与 KV 分配路径。

同一台 T4 的八个配对波次对比短流停顿、较慢长流 TTFT、吞吐，以及逐 token 输出。再用独立 trace 看 1792-token 首步是否收窄、执行步是否增加。尚未按真实服务 SLO 拟合代理参数，也未验证多于两条长流的公平性。

```bash
python cloud/make_serving_stage1_colab.py --compare-kv-prefill --prefill-concurrency 2 --shared-prefill-budget --output dist/serving_shared_prefill_colab.py
python benchmarks/run_serving_stage1.py --compare-kv-prefill --prefill-concurrency 2 --shared-prefill-budget --port 8030 --output-root dist/shared_prefill
```

## 固定到达率混合压测

真机结果及逐 token 一致性检查见 [T4 固定到达率混合压测](../results/t4_kv_prefill_fixed_rate_20261117.md)。

A1/A2 使用每请求前缀感知预算，B 使用批次共享预算。每个阶段预热后分别按 6 和 10 请求/秒回放 80 条请求。每 10 个发送位置包含 8 条 128/64 短流和 2 条 1536/1 长 Prefill。两个长请求的计划发送间隔为 1 ms，用来让它们有机会在 Decode 活跃时竞争。时间表按固定种子生成，发包按绝对时间推进，前一个请求是否完成不会改变后一个请求的计划到达时间。

保留所有实际发包时间、SSE 事件时间、输出 token 与 `/metrics` 快照。发包偏差是实际开始发 HTTP 请求的时间减去计划时间，用来检查负载是否按计划送达。短流指标用每条流最长的 SSE 间隔再计算 P95。长流看 TTFT P95。吞吐从首个计划发送位置计到最后一条请求结束，包含末尾排空。配合服务端队列直方图均值判断两档负载分别产生了多大排队压力。正式计时不打开 profiler。每档长流只有 16 条，P95 很容易受到少数请求影响，解释时需同时看两次对照是否一致。

```bash
python cloud/make_serving_stage1_colab.py --compare-fixed-rate --output dist/serving_fixed_rate_colab.py
python benchmarks/run_serving_stage1.py --compare-fixed-rate --port 8034 --output-root dist/fixed_rate
```

### 复查第 77 条短流的输出分歧

复用 10 请求/秒的 80 条请求和原发送时间表。A1/A2 用每请求预算，B 用共享预算。每组重放六次，其中四次使用普通请求，两次只给目标请求打开 top-10 logprobs。Scheduler 在目标的第 12 个输出 token 记录采样结果、batch row index 和同批每个请求的调度 token 数。离线检查用原始 SSE 响应核对 EngineCore 记录的 token，保留前 11 个 token 来判断两次回放能否比较同一位置的候选分数。

回放包含少量诊断日志。HTTP 返回的 logprobs 可用于检查候选是否接近，精度受评分、模型路径和数据类型影响。这轮用于排查输出分歧。正式时延和吞吐仍取自固定到达率实验。

```bash
python cloud/make_serving_stage1_colab.py --diagnose-fixed-rate-drift --output dist/serving_fixed_rate_drift_colab.py
python benchmarks/run_serving_stage1.py --diagnose-fixed-rate-drift --port 8037 --output-root dist/fixed_rate_drift
```

## 单路 Decode 的 GPU 空档

真机结果及 CUDA API 时间线归因见 [T4 单路 Decode 报告](../results/t4_decode_gaps_20261117.md)。

使用同一套 128 输入 / 64 输出的单路工作负载。A1/A2 使用 `FULL_AND_PIECEWISE`，B 将 `cudagraph_mode` 设为 `NONE`。三组保留 vLLM 的 Inductor 编译模式，以隔离 Graph 回放路径的变化。每组预热后计时 12 个串行请求，另外独立采集一个请求的 trace。 [vLLM CUDA Graph 模式](https://docs.vllm.ai/en/v0.33.0/design/cuda_graphs/)

用 GPU 步注解取出首 token 之后的 63 个 Decode 步。统计 kernel、memcpy、memset 时间的并集，再求每步的无事件空档。Graph 组用 trace 的 correlation ID 将 CPU `cudaGraphLaunch` 与 GPU 上的 graph kernels 对齐。分开记录 API 进入之前、API 进入到首个 graph kernel、graph kernel 执行跨度之内、末个 graph kernel 之后这四段中的空档。API 到首 kernel 的墙钟时间可能与其他 GPU 活动重叠，两个指标分别记录。

关 Graph 组还在离线审计时逐个对齐空档之后的首个 GPU 活动及其 CUDA API。可唯一关联时，以 API 入口切开空档，统计调用前与调用后的时间。同时保留关联不唯一或缺失的时间。该拆分给出 CPU 晚提交的时间上界，进一步区分 Python、CPU 调度或驱动开销需要更细的 host trace。

```bash
python cloud/make_serving_stage1_colab.py --compare-decode-gaps --output dist/serving_decode_gaps_colab.py
python benchmarks/run_serving_stage1.py --compare-decode-gaps --port 8040 --output-root dist/decode_gaps
```

## 开 Graph 默认路径的全贪心采样优化

真机结果和原始 trace 见 [T4 全贪心采样优化报告](../results/t4_greedy_sampler_20261118.md)。

默认路径在 temperature 全为 0 时仍调用 Gumbel 的三阶段归约。候选在应用 logits processors 之后，检查整个批次均为零温度、top-k 为全词表、top-p 为 1，并且 dtype、词表大小与布局适合框架已有的 `greedy_argmax`，随后直接调用该两阶段实现。返回同一份 processed logits，沿用后续 logprobs 和输出处理。

实际服务的 logits 为 FP16。候选同时扩展已有 argmax 的 dtype 入口，kernel 读入后继续转 FP32 归约。测试覆盖 FP16/FP32/BF16、1/3/8 行、4096/4097/151936 词表，分别检查随机值、跨块并列、部分遮罩、NaN 和全遮罩。先对比原生采样输出，再测同一 T4、开启 Graph 的 A/B/A 服务。每组独立预热后测 24 个单路请求，并独立采集 trace 核对采样 kernel 是否切换。原版 site-packages 保留，B 使用独立源码 overlay。

```bash
python cloud/make_serving_stage1_colab.py --compare-greedy-sampler --output dist/serving_greedy_sampler_colab.py
python benchmarks/run_serving_stage1.py --compare-greedy-sampler --port 8043 --output-root dist/greedy_sampler
```
