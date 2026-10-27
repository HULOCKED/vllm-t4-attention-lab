# vLLM CUDA/Triton 推理性能优化实验

本项目面向大模型推理性能分析与 GPU 算子优化，使用 vLLM 作为推理框架，优先使用 Triton 编写和分析 GPU kernel，必要时使用 CUDA C++ 做底层对照。

## 当前确定的范围

- 本地 GPU：NVIDIA GeForce RTX 3050 Ti Laptop GPU，4 GiB 显存
- 主环境：Windows + WSL2 + Ubuntu 24.04
- 本地用途：算子开发、正确性验证、微基准和小规模 profiling
- 云端用途：vLLM 端到端实验和较大负载验证
- 首个候选：fused residual add + RMSNorm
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

当前已完成 WSL2、PyTorch/Triton 隔离环境和最小 RMSNorm smoke test；尚未声称任何算子已经优化，也尚未产生正式性能结论。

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

## 2026-10-27 阶段结论

- T4 vLLM 服务 profiling 已完成，decode 主要时间集中在 GEMV/MatMul；RMSNorm 和 decode attention 占比较小。
- T4 prefill profiling 显示 `kernel_unified_attention` 是主要 CUDA 热点；T4 的 compute capability 7.5 不支持 `FLASH_ATTN` 后端。
- 本地 RTX 3050 Ti 上的 lm_head Triton microbenchmark 已完成：`block_n=1` 比 cuBLAS 慢约 2.30 倍，`block_n=4/8` 与 cuBLAS 基本持平，没有形成可接入 vLLM 的收益。
- fused add + RMSNorm 和 lm_head 两个候选均已完成“正确性—单算子—真实路径”验证，其中 RMSNorm 和简单 lm_head Triton kernel 均达到停止条件。
- 当前下一步是整理 T4 prefill/decode 报告，并在 GPU 额度恢复后用固定 workload 做一次最终复核；不再把未验证的 kernel speedup 宣称为端到端收益。
