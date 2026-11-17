# T4 单路 Decode 的 GPU 空档归因

同一台 Tesla T4、同一 vLLM wheel `be09292f0` 和 Qwen2.5-0.5B-Instruct FP16。A1/A2 使用 `FULL_AND_PIECEWISE`，B 使用 `NONE`，三组均保留 Inductor 编译。每组预热后串行计时 12 条 128 输入 / 64 输出请求，另用一条相同形状的请求做 Profiling。36 条计时请求均返回 64 个 token，对应请求在三组间逐 token 一致。 [实验与复现](../docs/serving_stage1.md#单路-decode-的-gpu-空档)

| 指标 | A1 开 Graph | B 关 Graph | A2 开 Graph |
|---|---:|---:|---:|
| TPOT P50（ms/token） | 5.59 | 26.88 | 5.76 |
| E2E P50（ms） | 386.51 | 1,753.12 | 400.13 |
| 输出吞吐（token/s） | 164.99 | 35.92 | 159.87 |
| 63 个 Decode 步的跨度合计（ms） | 277.30 | 2,241.87 | 287.90 |
| 步内 GPU 事件空档合计（ms） | 12.20 | 1,885.23 | 13.15 |
| 步内已记录 GPU 活动并集（ms） | 265.10 | 356.64 | 274.75 |
| 步内 kernel 事件数 | 18,715 | 18,652 | 18,715 |
| 实际回放 Graph 的 Decode 步数 | 63 / 63 | 0 / 63 | 63 / 63 |

以两次 A 的均值为参照，关闭 Graph 后 TPOT P50 增至 **4.74 倍**。独立 trace 中，步内空档约占 Decode 步总跨度增量的 **95.6%**。两次 A 都记录到 18,270 个有 Graph ID 的 kernel 事件，每步 290 个。B 的 18,652 个步内 kernel 事件可关联到 18,652 次 host launch 调用。Graph 把大量逐 kernel 提交集中成每步一次回放，GPU 跨 Decode 步的空档则从 A1/A2 的 0.63/0.69 ms 增至 B 的 22.39 ms。

```text
关 Graph 后，63 个 Decode 步内的 GPU 事件空档

上个 GPU 活动结束 ──────────── CUDA API 入口 ─── 下个 GPU 活动开始
                     1,663.42 ms                    221.80 ms
                        88.2%                         11.8%
```

在关 Graph 组，下一次 CUDA API 的入口为所有步内空档提供了可唯一关联的时间切分点。**88.2% 的空档发生在宿主线程进入下一次 CUDA 调用前**，说明提交节奏是本次关 Graph 回归中首先定位到的瓶颈。调用前区间可能包含 Python、框架和线程等待等开销，当前数据还无法细分。调用后区间从 API 入口计至后续 GPU 活动，可能包括 API 执行和排队等待。

开 Graph 后，A1/A2 残留的步内空档中分别有 **9.20 和 10.31 ms** 位于首个至末个 graph kernel 的时间跨度内，占两次 A 步内空档约 75% 和 78%。这部分目前定位到 Graph 回放跨度内部，具体依赖和硬件来源仍待进一步证实。统计基于 trace 中 kernel 和 GPU 内存操作的时间并集，每组仅一份诊断 trace。

原始 ZIP 为 4,115,908 字节，SHA256 `c6d11ed55f485981624b945fb042958e9f1bbd16ba07e0f759effbb0eb574f8c`。离线审计复核了 37 个清单成员、三组实际编译配置、逐 token 输出、延迟和原始 trace，结果为 `PASS`。 [原始 ZIP](artifacts/serving_decode_gaps_20261117/evidence.zip) · [审计](artifacts/serving_decode_gaps_20261117/audit.json)
