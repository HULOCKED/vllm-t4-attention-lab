# 在活跃 Decode 中注入长 Prefill

在 Colab Tesla T4（SM75）上沿用[系统基线](t4_serving_stage1_20261115_summary.md)的 vLLM wheel、Qwen2.5-0.5B-Instruct FP16、原版 TRITON_ATTN 和 2048 批次 token 预算。每对都发相同的三个短请求，三条流各至少收到 8 个 token 后，仅实验组发送第四条 1536 / 1 的长请求。计时共八对，每组分别用从锚点起的 16 个出 token 间隔中的最大值。详见[复现实验](../docs/serving_stage1.md#decode-中途注入长-prefill)。

## 正式计时

| 配对 | 三条短请求的最长出 token 间隔增量中位数（ms） |
|---:|---:|
| 0 | 192.99 |
| 1 | 193.45 |
| 2 | 194.98 |
| 3 | 182.17 |
| 4 | 190.33 |
| 5 | 193.53 |
| 6 | 180.64 |
| 7 | 198.23 |

八对增量的中位数为 **193.22 ms**。八对全部出现增量。正式计时未启用 Profiler。

## 诊断轮的执行时间线

| 诊断轮 | GPU 步中的 Prefill / Decode token | GPU 步注解跨度（ms） | 与三条出 token 停顿分别重叠（ms） |
|---|---:|---:|---|
| 0 | 1536 / 3 | 220.12 | 177.87 / 178.12 / 177.66 |
| 1 | 1536 / 3 | 308.31 | 278.20 / 278.13 / 278.59 |

两轮都在注入请求的客户端发送至首 token 窗口内找到 `execute_context_1(1536)_generation_3(3)`。这说明调度器把整条长 Prefill 与三条在跑的 Decode 放进同一执行步。三条短流都在该 GPU 步执行期间出现长间隔。GPU 注解跨度和重叠量来自开启 Profiler 的诊断请求，正式延迟用上方独立配对结果。 [vLLM GPU Worker 的步注解](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu_worker.py)

```text
短流 A/B/C    … token  ────────────── 等同一执行步 ────────────  后续 token …
GPU         [ Decode ][        1536 个 Prefill + 3 个 Decode token       ][ Decode ]
长请求                      ↑ 运行长 Prefill
```

下一步检验缩小单步长 Prefill 的 token 数，能把多少最长出 token 间隔分摊到多个执行步。保持请求与服务配置中其余变量一致，同时测短流最大间隔、TPOT、长请求 TTFT 和总吞吐，并以 trace 确认实际分块。若现有机制能达到目标，测清代价后再判断是否值得改 Scheduler。

本表和结论来自 Colab 完成输出，ZIP 生成时已核对成员哈希。本地归档待下载。证据路径为 `/content/vllm_serving_stage1_jof0t3zh/runs/injection_20261116_063535_566106_utc.zip`，大小 1,810,813 字节，SHA256 `ef5939488ca8b0acd4905bed6172269406ae3557a3f9d1ad23092ff6e765da8c`。
