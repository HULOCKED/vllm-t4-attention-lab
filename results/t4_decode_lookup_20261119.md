# T4 单路流式 Decode 的 n-gram A/B/A

Tesla T4、Qwen2.5-0.5B-Instruct FP16、固定官方 vLLM `be09292f0`、PyTorch `2.14.0+cu130` 和 Triton `3.8.0`。同一 Colab 会话按 A1 原版 → B 启用 V2 `ngram` → A2 原版启动服务。B 的草稿上限为 2，匹配长度 2–5。三轮使用相同输入、单请求串行，预热后关闭 profiler 计时。统一输出 64 token，Prefix Caching 关闭。三个负载分别汇总。 [实验入口和离线重放](decode_lookup_feasibility_20261118.md)

## 端到端结果

B 的相对变化以两次 A 的指标算术平均为基线。

| 负载 | 每组请求数 | TPOT P50 A1 / B / A2（ms/token） | B 的 TPOT P50 变化 | B 的 E2E P50 变化 | B 的草稿接受率 | B 与 A1 的逐 token 一致 |
|---|---:|---:|---:|---:|---:|---:|
| 历史随机 token prompt | 24 | 5.694 / 2.047 / 5.938 | −64.8% | −58.1% | 866/1342（64.5%） | 24/24 |
| 常规问答、代码、翻译等短提示 | 16 | 5.698 / 5.075 / 5.973 | −13.0% | −13.8% | 86/1844（4.7%） | 12/16 |
| 刻意重复的复制任务 | 4 | 5.752 / 2.336 / 6.057 | −60.4% | −55.9% | 148/212（69.8%） | 4/4 |

常规短提示组由 8 个独立 prompt 各运行两次。两次原版 A 的全部 44 条请求逐 token 相同。B 的 4 条分歧对应两个独立 prompt，并在重复请求中重现。第一处差异分别出现在第 18 个 token（A1/A2 为 14777，B 为 105053）和第 10 个 token（A1/A2 为 382，B 为 1447）。前者为 B 的单 token SSE 消息，后者是包含第 8 至 10 个 token 的 SSE 消息。现有记录能定位分歧请求和位置，具体产生分歧的 logits 或验证步骤需要另行采集。只对齐输出一致的 12 条短提示时，B 的 TPOT P50 为 5.126 ms/token，对两次 A 的均值下降 **12.2%**。这是事后子集分析。

重复对照组样本量为 4。历史组原始 prompt 是随机 token，生成可出现循环。高接受率组的结果适用于此次负载。按客户端相邻 SSE 消息到达时间统计，历史组的间隔 P95 为 **7.30 / 7.45 / 7.43 ms**，而该组的 TPOT P50 降低了 64.8%。一次验证可以交付多个 token，因此按 token 平摊的时间下降时，消息之间的尾部等待仍可能接近原来。

## CUDA Graph 路径核验

正式计时之外，对同一个有 130 个输入 token 的重复对照 prompt 单独采样。

| 诊断 trace | A1 | B | A2 |
|---|---:|---:|---:|
| Decode 步 | 63 | 25 | 63 |
| 单步调度的 Decode token | 1 | 3 | 1 |
| CUDA Graph launch 次数 | 63 | 25 | 63 |
| GPU Decode 步跨度 P50（ms） | 4.569 | 4.670 | 4.884 |
| `_ngram_scan_kernel` / `_ngram_finalize_kernel` | 0 / 0 | 26 / 26 | 0 / 0 |

25 个三行校验步保留 CUDA Graph。该诊断请求的速度收益与需要执行的目标模型步数减少相符。常规提示的低接受率、高草稿数，以及两个 prompt 的可复现分歧，提供了后续调度和校验路径优化的用例。当前实验只启用了 vLLM 内置配置，尚未运行跳过无匹配草稿的改动。

## 证据

原始 ZIP 为 2,183,616 字节，SHA256 `de290a616afb7b9b48656e0361d4b745f3e663154afae850b01508680f03ccde`，与 Colab 一致。离线审计 `PASS` 校验了 64 个清单文件、132 条正式请求、控制变量、指标和三份 GPU trace。服务试验的正确性结论为 `TOKEN_MISMATCH`。 [原始 ZIP](artifacts/serving_decode_lookup_20261119/evidence.zip) · [审计 JSON](artifacts/serving_decode_lookup_20261119/audit.json)
