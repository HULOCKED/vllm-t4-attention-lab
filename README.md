# vLLM CUDA/Triton 推理性能优化实验

本项目面向大模型推理性能分析与 GPU 算子优化，使用 vLLM 作为推理框架，优先使用 Triton 编写和分析 GPU kernel，必要时使用 CUDA C++ 做底层对照。

先读[项目导读与复现入口](docs/project_guide.md)：用一张图说明瓶颈、改动、验证和根因，并区分自己的代码贡献与成熟 CUDA 后端的对照。无需 GPU 可运行 `python scripts/verify_project_evidence.py`，从原始归档重算主线结论。

## 当前确定的范围

- 本地 GPU：NVIDIA GeForce RTX 3050 Ti Laptop GPU，4 GiB 显存
- 主环境：Windows + WSL2 + Ubuntu 24.04
- 本地用途：算子开发、正确性验证、微基准和小规模 profiling
- 云端用途：vLLM 端到端实验和较大负载验证
- 当前主线：T4/SM75 上 Triton Attention 的线程束配置优化
- 早期候选：fused residual add + RMSNorm、简单 lm_head GEMV
- 选题原则：先用 profiling 证明瓶颈和收益空间，再决定是否修改

## 证据链

```text
真实推理路径
  -> profiling 定位瓶颈
  -> PyTorch reference / baseline
  -> Triton 或 CUDA 实现
  -> 数值正确性
  -> 单算子性能
  -> vLLM 端到端性能
```

单算子加速不能直接等同于服务加速。最终报告会分别记录 kernel、调用路径和端到端指标，并说明适用 shape、dtype、布局和退化场景。

## 项目状态

2026-11-04 [CUDA FA2 同输入与引擎对照](results/t4_attention_flashinfer_20261104_summary.md)完成：修复独立 SDK 的版本和链接布局后，成熟 FlashInfer FA2 在 28 个输入、84 个版本检查和 588 个 GPU 时间样本中通过；q964 原版 Triton / CUDA 单算子配对比约 28.6×。随后144条原生 `LLM.generate` A/B/A 请求中，512/964/2001 token 中位延迟下降约34.3%/58.9%/75.0%，生成token一致、选中token logprob误差通过，后端文件已还原。q128基线漂移14.1%超限，不宣传稳定收益。原生引擎结果与先前HTTP指标分开，已有上游FlashInfer恢复PR不重复提交。

同日补齐实际 CUDA 指令证据：真实 q964 FA2 启动符号与 SM75 SASS 中含272条静态HMMA的函数精确匹配，完整二进制、反汇编和trace已下载并离线审计。它与Triton FMA路径的证据对应，但不等于测量了Tensor Core利用率，也不能单独解释全部性能差距。

2026-11-03 接续发现：[实际 PTX 根因检查](results/t4_attention_codegen_20261103_summary.md)确认，本轮 T4 上的原版及候选 Attention 都使用 FMA、没有生成 MMA；相同最小 `tl.dot` 的 SM80 仅编译对照生成 MMA。现有 warp 调优改善的是该 FMA 路径，不等于恢复 Tensor Core。CUDA FlashInfer 对照首次遇到 nvcc 13.4 / runtime 13.0 头文件混用，已准备独立匹配 SDK。随后 Colab 明确达到 GPU 使用量上限，停止 GPU 操作；PTX、成功与失败诊断都已取回本地。[接续点](cloud/attention_gpu_checkpoint_20261103.md)记录下一步，避免重跑已完成实验。

2026-11-03 [固定上游官方 wheel 的完整证据链](results/t4_attention_upstream_e2e_20261103_summary.md)完成：在 commit `be09292f0` 的独立官方 wheel 环境（torch 2.14 / Triton 3.8）中，56 个算子版本检查、392 个 GPU 计时和 144 条 HTTP A/B/A 样本通过。命中算子约快 1.36～1.79×，512/964/2001 token 的 HTTP 中位延迟分别下降 14.4%/22.7%/28.7%；128 token 仍无稳定收益。三份真实服务 trace 确认 128/64/128 线程，源码已还原。环境、服务和算子证据均已取回本地审计，本轮未完成云盘持久备份。实测的[上游补丁](patches/vllm_be09292f0_sm75_attention_warps2.patch)已导出；尚未发布 PR，也不声称覆盖官方完整测试矩阵。

下述记录保留各阶段当时的验证范围。

2026-11-03 [固定上游 Attention 文件 GPU 验证](results/t4_attention_upstream_file_20261103_summary.md)完成：在 wheel 依赖下，28 个输入、56 个版本检查和 392 个计时样本通过，命中输入约快 1.34～1.82×。这是单文件验证，完整主线构建和端到端尚未验证；原始包已取回本地，本轮云盘授权未成功。

2026-11-03 [边界与 KV 前缀验证](results/t4_attention_boundaries_20261103_summary.md)已完成：28 个合成输入、84 个版本用例、588 个计时样本全部通过并归档，补充 q≥128 非零前缀的实际命中与数值证据。q128 的单算子加速不改变此前 HTTP 无稳定收益的结论；未修改已验证策略。

2026-11-02 已完成[上游适配评审](results/t4_attention_upstream_review_20261102.md)：补丁可在固定主线快照中应用、解析并精确撤销，但尚无该快照的 GPU 结果；已记录短请求和非零 KV 前缀的覆盖缺口，并准备本地性能讨论草稿。已验证的源码和上传包保持不变。

2026-11-01 清理版复测已完成：8 组 GPU 正确性/策略检查、144 条 HTTP A/B/A 样本和真实服务 trace 均通过。512/964/2001 输入 token 的中位延迟分别下降约 13.6%/22.1%/28.4%；128 token 无稳定收益。源码已还原，云盘和本地原始数据均完成哈希校验。详见[清理版复测报告](results/t4_attention_clean_repeat_20261101_summary.md)及[离线审计](results/artifacts/attention_clean_20261101/audit.md)。尚未提交上游 PR。

2026-10-30 已在 vLLM 0.32.0 的真实 T4 推理路径中验证一个带条件保护的 `num_warps=2` Attention 候选：

- 原版与候选均通过 23 组 FP32 参考正确性检查；13 组 CUDA Graph 单算子测速的加速比为 1.55～1.73 倍。
- 串行、生成 1 个 token 的 HTTP A/B/A 实验中，512/964/2001 输入 token 的中位耗时分别下降约 15.9%/21.5%/28.3%。2001 token 的对照中位数约 328 ms，候选约 235 ms。128 token 虽观察到约 4.0% 差异，但样本范围重叠，暂不作为稳定收益。
- 各长度均确认命中真实候选路径；生成 token ID 与选中 token 的 logprob 核对通过。实验结束已还原原版源码。
- 原始数据已导入本地并完成清单、输出、计时和日志复核；实际测试版本已导出为可审阅的[实验补丁](patches/README.md)。尚未验证并发吞吐量、其他 GPU 或上游兼容性，也未提交上游 PR。

实验条件、统计口径与限制见 [端到端 A/B/A 报告](results/t4_attention_e2e_aba_20261030_summary.md)、[单算子扩展验证](results/t4_attention_warps2_validation_20261030_summary.md) 和 [原始数据审计](results/artifacts/attention_20261030/audit.md)。完整压缩包、逐请求 CSV 和审计 JSON 位于 `results/artifacts/attention_20261030/`；不需要 GPU 即可重新审计。

## 早期探索记录（历史）

首轮探索性 microbenchmark 已完成：在 RTX 3050 Ti 上，功能性 Triton fused add + RMSNorm 相对 PyTorch eager 的分离实现，在 rows=1～512、hidden size=4096 的测试范围内约快 3.9～7.7 倍。该结果只证明融合 kernel 值得继续分析，不能当作 vLLM 端到端收益；原始数据和测量定义见 [results/README.md](results/README.md)。

FP16/BF16 多 shape 扫描和本地原地语义检查也已通过；工作区 vLLM v0.23.0 源码确认了相同的原地语义。当前结果仍只与 PyTorch eager 分解实现比较，下一道真实门槛是与 vLLM CUDA kernel 做 A/B，而不是直接把 eager speedup 当成 vLLM 收益。

真实 A/B harness 已准备好；本地未安装 vLLM 扩展时会明确失败并提示前置条件，避免产生错误 baseline。

Triton `num_warps` 扫描显示最优配置依赖 rows、hidden size 和 dtype，后续优化会以 shape-aware 配置或 autotune 为方向。

`torch.compile` 对照也已加入：在 hidden size=4096 的 FP16 测试中，手写 Triton 相对 Inductor 约快 1.94～2.48 倍。这个 baseline 比 eager 分解更接近实际工程比较，但最终仍需与 vLLM CUDA custom op 做 A/B。

首个 T4 真实 A/B 已完成：vLLM 0.32.0 的 CUDA kernel 在全部 12 个 FP16 shape 上都快于当前 Triton，Triton 慢约 1.06～2.21 倍。这个结果把优化问题从“是否融合”收敛为“如何匹配 vLLM 的向量化、block size 和并行度”。

warp 和连续访存提示复测后仍未超过 vLLM；RMSNorm 作为首个候选已达到停止条件，下一阶段转向真实 vLLM 服务 profiling，避免继续在成熟 CUDA kernel 上做低收益微调。

首个 T4 服务 profile 已完成。当前具体热点集中在 GEMV/MatMul，`kernel_unified_attention` 约 3.2ms，两个 fused add/RMSNorm Triton 路径合计约 3.0ms；RMSNorm 不是首要瓶颈。下一步先解析 trace 中 GEMV/MM 的 shape 和 prefill/decode 归属，再决定是否研究 decode GEMV、权重布局或调度路径。

补采的长 prompt prefill profile 已完成：`kernel_unified_attention` 约 189ms，占主要 CUDA 时间；`aten::mm` 约 58.6ms，GEMV 约 32.3ms。项目现在有两个清晰方向：decode 的 GEMV/lm_head，或 prefill 的 unified attention。先做 attention backend A/B，再决定是否进入自定义 CUDA/Triton attention kernel。

后续实验固定记录模型、源码 commit、GPU/驱动、CUDA/PyTorch/Triton 版本、shape、dtype、warmup、测量方法和原始结果。当前 WSL 的 PyTorch CUDA profiler 还受到 CUPTI 初始化限制，暂以 CUDA Event 作为设备计时，待云端或驱动环境可用后补充 kernel trace。

## 2026-10-27 阶段记录（历史）

- T4 vLLM 服务 profiling 已完成，decode 主要时间集中在 GEMV/MatMul；RMSNorm 和 decode attention 占比较小。
- T4 prefill profiling 显示 `kernel_unified_attention` 是主要 CUDA 热点；T4 的 compute capability 7.5 不支持 `FLASH_ATTN` 后端。
- 本地 RTX 3050 Ti 上的 lm_head Triton microbenchmark 已完成：`block_n=1` 比 cuBLAS 慢约 2.30 倍，`block_n=4/8` 与 cuBLAS 基本持平，没有形成可接入 vLLM 的收益。
- fused add + RMSNorm 已完成真实 vLLM custom op 对照；简单 lm_head Triton 仅完成本地单算子筛选，未接入真实 vLLM 路径。两者均未形成服务加速，停止继续微调这些简单实现。
- 当前下一步是整理 T4 prefill/decode 报告，并在 GPU 额度恢复后用固定 workload 做一次最终复核；不再把未验证的 kernel speedup 宣称为端到端收益。
