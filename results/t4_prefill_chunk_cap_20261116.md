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

三个块的新 query 数都为 512。后面的 chunk 会读到更长的历史 KV，理论上的 causal attention query-key 对数随前缀长度增长。实际观察到的步时长与这一解释相符。要拆清 Attention 和其他 kernel 各贡献多少，需用原始 trace 按三个步分别计算。后续可评估依据前缀长度估算单步工作量，以及是否只在 Decode 活跃时收紧该预算。评估需对照原版与静态 512，并覆盖纯 Prefill 和混跑场景。

## 证据

Colab 上的封包通过成员哈希检查。原始 ZIP 待本地复核，路径 `/content/vllm_serving_stage1_gyelwfa5/runs/chunk_cap_20261116_071608_888682_utc.zip`，大小 2,890,446 字节，SHA256 `3f5f94a07d8bf94924083bb7f2d40d37259ee4e30acc61f39047da1ffc3504a2`。
