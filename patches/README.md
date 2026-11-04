# SM75 Attention 实验补丁

当前主线请先看 [vllm_be09292f0_sm75_attention_warps2.patch](vllm_be09292f0_sm75_attention_warps2.patch)：它对应固定上游官方wheel中实际验证的候选。[核心代码导读](../docs/core_code_walkthrough.md)解释条件、启动配置和验证方法。以下0.32.0版本及各阶段评审记录保留作历史依据；“尚未提交上游PR”与“已上传个人仓库”是不同状态。

`vllm_0.32.0_sm75_attention_warps2_experiment.patch` 是 Colab A/B/A 中**实际测试的 B 版本**与原版之间的精确差异。它保留了实验用的首次命中日志，没有将未测过的清理版冒充已验证版本。

目标文件：`vllm/v1/attention/ops/triton_unified_attention.py`。

| 版本 | SHA256 |
|---|---|
| 原版 wheel 源文件 | `a1d13e015969ce0b80a1024ba9e9703bfa50481cd9aa7d8f893f6cc955e657a1` |
| 实际测试的 B 版本 | `f21956508d3cac46b6fb67a4e86924f478ee0ea0a864534e7e32c1f8fc0bce22` |
| 清理版（2026-11-01 GPU 复测通过） | `97ad1c1e80c912818edaa8035892a0b70477d06218985ef429ae74d45d31ddf4` |

补丁针对归档的 vLLM 0.32.0 wheel 源码；仅凭版本号不能保证任意源码快照完全一致。

## 改动与适用范围

命中条件时，将原本由 Triton 默认选择的 `num_warps=4` 调为 2。Attention 算术、分页地址、遮罩、BLOCK_M/BLOCK_Q 与 tile size 不变。

条件覆盖 SM75 CUDA、FP16、14 个 Q head / 2 个 KV head / head size 64、单序列、128～2001 query token、16/32 page size、普通因果 Prefill。量化、滑窗、额外 bias/sink、TD、其他设备及一 token Decode 等路径保留原策略。

合成算子验证通过 23 组 fixture，13 组测速加速 1.55～1.73 倍。真实服务在 2001 输入 token、并发 1、输出 1 token 时，本轮 HTTP 中位耗时约下降 28.3%；128 token 的约 4% 差异因样本范围重叠，不作为稳定收益宣传。

## CPU 复核

在 WSL 中完整运行：

```bash
cd /mnt/d/study/yan/xiangmu/aibushu/experiments/vllm_cuda_internship
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/analyze_attention_evidence.py \
  --archive results/artifacts/attention_20261030/evidence.zip \
  --output-dir results/artifacts/attention_20261030 \
  --patch-output patches/vllm_0.32.0_sm75_attention_warps2_experiment.patch
```

该命令校验原始文件哈希、重新计算 HTTP 统计、核对输出与服务日志，并在独立临时目录内检查：

1. `git apply --check` 成功；
2. 应用后与实际测试的 B 源码逐字节一致；
3. 反向应用后与原版逐字节一致；
4. 候选源码语法有效。

它不启动 GPU 服务，也不修改已安装的 vLLM。归档中的 Python/pyc 文件只作为证据读取，不会被执行。

## 清理版与下一轮验证

`vllm_0.32.0_sm75_attention_warps2_clean.patch` 去掉了逐 shape 命中日志、全局集合及 stride 元组的构造。保护条件的 AST 与上一轮实际测试版本一致，保留同样的运行时设备和 shape 检查；该具体源码版本已在 2026-11-01 完成 GPU 复测。

本地 CPU 检查已通过：原保护条件的 29 个用例、补丁应用/反向还原、6 个上传文件的语法、12 组输入的确定性与长度，以及真实归档 GPU trace 的线程数解析和错误线程数拒绝。检查结果在 `results/artifacts/attention_clean_candidate/cpu_checks.json`。

`cloud/attention_clean_repeat_bundle.zip` 的 8 组 GPU 数值和启动策略探针、英文/中文/代码三类输入的 144 条 A/B/A 计时全部通过。真实服务 trace 各有 24 次 Attention 调用，启动线程数为 128/64/128；profiler 停止并再次预热后才计时。512/964/2001 token 的延迟下降约 13.6%/22.1%/28.4%，128 token 无稳定收益。云盘与本地归档已校验，源码已还原。

冻结报告中的 `independent_session=False` 保留原样，不标为受控的跨会话独立复现。结果见[清理版报告](../results/t4_attention_clean_repeat_20261101_summary.md)，操作说明见[清理版复测](../cloud/attention_clean_repeat.md)。

## 贡献评审仍需处理的事项

2026-11-03 最新：commit `be09292f0` 的[官方 wheel 算子与服务验证](../results/t4_attention_upstream_e2e_20261103_summary.md)完成。[vllm_be09292f0_sm75_attention_warps2.patch](vllm_be09292f0_sm75_attention_warps2.patch)从实际服务证据导出，SHA256 为 `3d8f3e79700738e65c9b820f35de19ad3fac8ed516fb2cb808400fc1bb14fd4e`；应用后精确等于已测试候选，反向应用后精确还原上游。56 个算子版本检查、392 个 GPU 样本和 144 条 HTTP 样本通过，补上该上游官方 wheel 的服务集成证据。仍需评审模型专用范围、短请求收益、最终集成方式及官方回归覆盖；没有创建 PR。下述记录是较早阶段的评审状态。

2026-11-03 [固定上游 Attention 文件 GPU 验证](../results/t4_attention_upstream_file_20261103_summary.md)已通过：单文件在 wheel 依赖中运行的数值、实际启动和计时证据齐备；完整主线服务兼容性尚未验证。下述早期评审状态以该报告的验证范围为准。

2026-11-03 已完成[边界与非零 KV 前缀合成验证](../results/t4_attention_boundaries_20261103_summary.md)：28 个输入、84 个版本数值与 launch 检查全部通过。已补充 11 个命中的前缀输入；不能据此扩大 guard 或替代主线 GPU 复测。

2026-11-02 的[上游适配评审](../results/t4_attention_upstream_review_20261102.md)已固定官方 commit，验证补丁可机械应用并还原，同时记录 KV 前缀覆盖和 q128 收益问题；没有将主线版本标记为 GPU 验证通过。

- 当前尚未提交上游 PR。清理版 GPU 验证已完成；仍需针对目标上游分支适配，评审范围（包括 128 token 无稳定收益）及运行时条件检查，并验证任何新拟提交版本。
- 真实服务 trace 支持每 CTA 寄存器分配减少、静态可驻留 CTA 从 2 到 4；估计 warp occupancy 均为 25%，尚无 Nsight 硬件计数器证明实际驻留 CTA 或 stall 的变化。
- 需要独立会话复测，并针对最终拟支持的范围补充回归覆盖。现有数据不支持跨 GPU、BF16、量化或并发吞吐量结论。

完整数值与限制见 [端到端报告](../results/t4_attention_e2e_aba_20261030_summary.md)；原始样本复核见 [本地审计](../results/artifacts/attention_20261030/audit.md)。
