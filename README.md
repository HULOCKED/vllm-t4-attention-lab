# vLLM 在 Tesla T4 上的性能分析与优化

在 Tesla T4 上分析 vLLM 的 Prefill、Decode 和混跑调度。通过 CUDA trace 定位瓶颈，用逐 token 对照、算子计时和服务 A/B/A 验证 Triton 与 CUDA Graph 优化。

本仓库保存个人实验代码、复现脚本、性能报告和提交历史。

## 最新实验结果

| 实验 | T4 实测结果与适用范围 | 报告 |
|---|---|---|
| 单路 Decode LM Head | 贪心采样的 INT8 筛选配合 CUDA Graph 条件回退。固定输入服务压测中，P50 TPOT 下降 **13.75%**，输出吞吐提高 **15.16%**。 | [服务 A/B/A](results/local_3050ti_lm_head_screen_20261118.md#连续批处理下的适用范围) |
| 多行 Decode LM Head | 双行原型把回退从 12/128 批降到 5/128 批，P99 仍为原版的 **1.94 倍**。四行原型的中位耗时也高于基线，服务沿用原版批量 FP16 GEMM。 | [多行专项验收](results/local_3050ti_lm_head_screen_20261118.md#多行-decode-专项验收2026-11-30) |
| Decode RoPE 与分页 KV 写入融合 | 服务 trace 中，该段的 GPU 中位耗时下降 **44.85%**，三臂生成序列逐 token 一致。 | [融合实测](results/t4_rope_kv_decode_20261121.md) |
| 长 Prefill Attention | 512、964、2001 输入 token 的 HTTP 中位延迟分别下降 **14.4%、22.7%、28.7%**。 | [Attention 服务验证](results/t4_attention_upstream_e2e_20261103_summary.md) |

## 先看什么

- [系统性能分析第一阶段](docs/serving_stage1.md)：端到端流式基线、Prefill/Decode 时间线，以及原始 T4 trace 的复盘。
- [项目导读与复现入口](docs/project_guide.md)：范围、实验口径、环境与完整运行入口。
- [核心代码导读](docs/core_code_walkthrough.md)：分页 KV、GQA、Triton 映射、策略保护与计时方法。
- [实际测试的补丁](patches/vllm_be09292f0_sm75_attention_warps2.patch)：只改变命中配置的启动参数。
- [实验历史](docs/experiment_history.md)：RMSNorm、GEMV 筛选及各阶段验证过程。

## 问题与改动

```mermaid
flowchart LR
    A[真实推理 profiling] --> B[长 Prefill Attention 热点]
    B --> C[有条件的 4 warps 改为 2]
    C --> D[正确性与单算子验证]
    D --> E[HTTP A/B/A]
    E --> F[实际 PTX 与 CUDA SASS 对照]
```

固定条件：Tesla T4 / SM75、FP16、Qwen2.5-0.5B-Instruct，vLLM 官方 commit `be09292f0904ae594c5eeca401a926baefb90be5` wheel，torch `2.14.0+cu130`、Triton `3.8.0`。受保护策略针对单序列、14 Q heads / 2 KV heads / head size 64、128～2001 query tokens、page16/32和普通因果 Attention等配置。其余配置回退；完整条件以补丁为准。

本地 RTX 3050 Ti 4GB / WSL2 用于学习和早期小算子验证；报告中的 T4 数字不能直接套到本机。

## 主要结果：区分三个口径

| 实验 | 比较对象与方法 | 观测结果 |
|---|---|---|
| 自己的 Triton 策略，单算子 | 原版与条件2-warps；28输入、56版本检查、392个交错CUDA Graph样本 | 命中输入约快1.36～1.79× |
| 自己的 Triton 策略，HTTP | 144条预热后A/B/A；串行、非流式、每请求1个输出token | 512/964/2001输入token的中位延迟下降14.4%/22.7%/28.7% |
| 已有 CUDA FA2，同输入单算子 | 原版Triton、条件2-warps、FlashInfer；84版本检查、588样本 | q964/prefix0/page16的原版/CUDA配对比约28.6× |
| 已有 CUDA FA2，原生引擎 | 144条原生LLM.generate A/B/A；串行、1个输出token | 512/964/2001 token墙钟耗时下降34.3%/58.9%/75.0% |

自己的策略结果见[官方wheel算子与HTTP报告](results/t4_attention_upstream_e2e_20261103_summary.md)。CUDA结果见[同输入与引擎对照报告](results/t4_attention_flashinfer_20261104_summary.md)。FlashInfer是成熟开源实现，CUDA对照不作为自己编写的Tensor Core kernel贡献。

q128没有稳定的端到端收益：Triton HTTP样本存在重叠，CUDA原生引擎基线漂移14.1%超出预定10%界限。原始结果完整保留。以上指标分别是kernel时间、HTTP往返耗时和原生引擎墙钟耗时，不是并发吞吐量或流式TTFT。

## 深入到实际指令

[实际Triton PTX](results/t4_attention_codegen_20261103_summary.md)表明本轮SM75 Attention使用FP32 FMA、没有MMA；相同最小dot的SM80对照生成MMA，但仅编译、没有在T4运行。后续真实FA2启动符号与其SM75 SASS函数精确匹配，函数内含272条静态HMMA指令。

这说明warp调优改善了现有FMA路径，CUDA对照提供了进一步的性能空间证据。静态指令数不是动态执行量或Tensor Core利用率，算法、分块与访存差异也不能忽略。

## 无 GPU 离线复核

仓库根目录，Python 3.10+，只用标准库：

```bash
python scripts/verify_project_evidence.py
```

该入口核验六条主线归档的SHA256、文件清单与实际脚本，从原始记录重算统计。原始归档中的Python与共享库只读取，不执行。完成标记是 `EVIDENCE_VERIFIED_WITH_PERFORMANCE_LIMITATION`，保留q128问题。不要使用 `python -O`。

GPU完整单元格及其前置条件见[复现入口](docs/project_guide.md)。重新审计已有数据与在新GPU会话复现实验是两件事。

## Attention 验证范围与下一步

模型输出检查覆盖token ID与选中token logprob，以及16-token decode smoke；不是全词表logits或完整质量评测。服务trace核对了128/64/128线程的真实启动配置；源码还原及异常日志保存在证据中。没有完成官方完整回归矩阵、所有split-K/chunked-prefill路由、跨GPU或并发性能验证。

后续优先理解和人工审阅当前代码，确定适合上游的集成方式，再对最终版本补必要回归。现有上游相关工作按[历史评审记录](results/t4_attention_upstream_review_20261102.md)去重；不把实验适用范围推广为生产通用配置。
