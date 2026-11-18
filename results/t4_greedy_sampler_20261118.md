# T4 默认 Decode 路径的全贪心采样优化

上一轮 Graph 开关对照定位到默认路径仍有逐步采样 kernel。temperature 为 0 的请求仍经过 Gumbel partial reduction、PyTorch argmax 和 gather。候选在 logits processors 之后为全贪心、无 top-k/top-p 过滤、受支持 dtype 和布局的批次直接复用框架的两阶段 greedy argmax。原版 helper 的 dtype guard 只允许 FP32/BF16，实际服务输入为 FP16，因此候选也扩展该 guard。Triton kernel 继续转 FP32 归约。 [补丁生成器](../benchmarks/greedy_sampler_policy.py) · [实验说明](../docs/serving_stage1.md#开-graph-默认路径的全贪心采样优化)

## 正确性与微基准

Colab 报告 60 个精确对照全部通过，覆盖 FP16/FP32/BF16、1/3/8 行、4096/4097/151936 词表，以及随机输入、跨块并列、部分遮罩、NaN 和全遮罩。比较双方的 token ID 要求完全相同。以下是单行 151936 词表的 `triton.testing.do_bench` CUDA event 耗时，每个配置测一次。

| 输入 dtype | 原生三阶段（μs） | 候选两阶段（μs） |
|---|---:|---:|
| FP16 | 28.43 | 13.86 |
| FP32 | 17.56 | 10.97 |
| BF16 | 14.19 | 8.42 |

## 服务 A/B/A

同一 T4、固定 vLLM wheel 与 Qwen2.5-0.5B-Instruct FP16，三组均开启默认 CUDA Graph。每组独立预热并计时 24 个串行 128 输入 / 64 输出请求，另采独立 trace。

| 指标 | A1 原生 | B 候选 | A2 原生 |
|---|---:|---:|---:|
| TPOT P50（ms/token） | 5.5945 | 5.6252 | 5.7458 |
| E2E P50（ms） | 383.36 | 387.34 | 393.33 |
| 输出吞吐（token/s） | 166.56 | 164.24 | 161.38 |

TPOT 相对两次 A 的均值降低约 0.79%，两次 A 自身相差约 2.70%。候选位于两次对照之间，当前观测尚未证明稳定的服务加速。默认服务每步为毫秒级，单算子节省仅十几微秒，另外还增加了主机保护条件检查。原始 trace 待下载后核对实际 kernel 替换、其余耗时与端到端输出一致性。

第一版只允许 FP32/BF16，在服务计时后未出现候选激活标记，实验被判失败。该版产物为 `greedy_sampler_20261118_064707_070978_utc.zip`，SHA256 `71ad332e931466022a109c3255bdaf3d9bedd75faf8e352233b793b1cd29462a`。上表来自补齐 FP16 入口后的完整 A/B/A。

修正版证据为 `greedy_sampler_20261118_065911_956770_utc.zip`，2,425,218 字节，Colab SHA256 `c74ad2e925d04b43d480f52b08fdab27d981ba5946cfde780fb2f52a75a237ae`。本文数值来自 Colab 可见输出，离线审计待收取原始 ZIP 后完成。
