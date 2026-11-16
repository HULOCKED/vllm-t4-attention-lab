# T4 长 Prefill 固定分块对照

基于[中途注入实验](t4_decode_prefill_injection_20261116.md)，同一 Colab T4 上分别运行 A1（0）、B（512）、A2（0）。三段复用固定 vLLM wheel、Qwen2.5-0.5B-Instruct FP16 和原版 TRITON_ATTN。Chunked Prefill 开启，Prefix Caching 关闭，全批次 token 预算统一为 2048。调整参数为 `--long-prefill-token-threshold`。每段用相同的八组 prompt，先预热并独立采一次诊断 trace。 [复现实验](../docs/serving_stage1.md#固定长-prefill-上限对照)

## 正式计时

| 指标 | A1 | B | A2 | B 相对两次 A 的匹配中位差 |
|---|---:|---:|---:|---:|
| 短流最大出 token 间隔（ms） | 197.88 | 115.67 | 202.53 | −83.12 |
| 短流 TPOT（ms/token） | 8.87 | 9.03 | 9.01 | +0.11 |
| 长流 TTFT（ms） | 227.50 | 254.23 | 241.15 | +17.98 |
| 整波输出吞吐（token/s） | 312.98 | 301.98 | 300.23 | −6.15 |

基线 A1/A2 最大出 token 间隔相差 4.65 ms，B 相对两次 A 的降幅约 42%。长流 TTFT 在 B 高于两次 A。吞吐的匹配差约 2%，A1/A2 本身相差约 4%，当前采样不足以区分小幅吞吐损失与时序漂移。输出吞吐限定这组四请求波次。B 和 A2 对 A1 的输出 token 分别通过了 24/24 条短流和 8/8 条长流逐项比较。

## GPU 步对齐

```text
A1  [───────────── Prefill 1536 + Decode 3 · 212.70 ms ─────────────]
B   [512 + 3 · 40.02 ms] [512 + 3 · 80.34 ms] [512 + 3 · 109.79 ms]
A2  [───────────── Prefill 1536 + Decode 3 · 218.21 ms ─────────────]
```

B 的三个 512-token 步都调度了三条短流的 Decode。最长停顿与最后一块在三条短流中各重叠约 107 ms。注解时长来自带 Profiler 的诊断轮，正式数字来自无 Profiler 的上表。

## 本地核算每一步的 kernel

把 rank0 trace 的 kernel 时间区间裁到各 GPU 步，按 kernel 名求累计时长。下表的两列 kernel 时长是事件时长之和，GPU 步则是时间跨度。三步各观察到 24 次 `kernel_unified_attention`。

| 同样 512 个新 token | 已处理的前缀 token | GPU 步跨度（ms） | Attention 累计（ms） | 其余 kernel 累计（ms） |
|---|---:|---:|---:|---:|
| 第 1 块 | 0 | 40.02 | 24.04 | 15.74 |
| 第 2 块 | 512 | 80.34 | 64.62 | 15.48 |
| 第 3 块 | 1024 | 109.79 | 95.02 | 14.56 |

从第一块到第三块，GPU 步增加 69.77 ms，而 Attention 累计增加 70.98 ms，其余 kernel 累计略降。增长集中在 Attention。理想全因果 Attention 下，对单个 head，前缀长为 `p`、这步新增 `q` 个 token 时，要处理的有效 query-key 对数是 `q × p + q × (q + 1) / 2`，本轮三块分别为 131,328、393,472、655,616。它是工作量近似，实际耗时还取决于 kernel、分块和 GPU 执行特性。本轮 trace 没有显存带宽计数器，硬件瓶颈类型仍待细查。

固定 wheel 的 Scheduler 在 `schedule()` 按 running 和 waiting 总数决定是否启用阈值，单请求可用整批预算。可选自适应逻辑按请求数计算公平份额作为阈值下限。进入 running 或 waiting 的 token 裁剪位置时，两处直接使用同一个阈值。这里值得测的方向是把**按新 token 数的预算**扩展到**按前缀估算的工作量预算**，先对照静态 512，并覆盖活跃 Decode 混跑、纯 Prefill 和多条长请求竞争。

## 证据

[原始 ZIP](artifacts/serving_chunk_cap_20261116/evidence.zip) 为 2,890,446 字节，SHA256 `3f5f94a07d8bf94924083bb7f2d40d37259ee4e30acc61f39047da1ffc3504a2`，与 Colab 一致。[本地审计](artifacts/serving_chunk_cap_20261116/audit.json) 验证了 58 个文件、24 个正式波次和三组 GPU trace，结果为 `PASS`。Kernel 分解在 `chunk_kernel_times` 字段，固定 wheel 的 Scheduler 源码包含在 ZIP 的 `upstream_scheduler.py`。
