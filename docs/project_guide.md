# 从瓶颈到证据：T4 上的 vLLM Attention 分析

项目已经完成一条具体的分析与优化闭环：先用真实服务 profiling 排除收益有限的 RMSNorm/GEMV 候选，定位 Prefill Attention，再实现带适用条件的 Triton 线程束策略，验证正确性、单算子与 HTTP 延迟，最后追到编译指令并用成熟 CUDA 后端对照。

理解具体实现请接着读[核心代码导读](core_code_walkthrough.md)；各阶段探索记录保存在[实验历史](experiment_history.md)，历史页中的“下一步”不代表当前任务状态。

## 核心问题和改动

```mermaid
flowchart TD
    A[真实 Qwen2.5-0.5B 推理] --> B[预热后 profile：长 Prefill Attention 占主导]
    B --> C[固定输入、FP32 参考、原始数据]
    C --> D[自己实现：命中条件时 4 warps 改为 2]
    D --> E[正确性 + 单算子 + HTTP A/B/A]
    E --> F[继续查根因：SM75 Triton PTX 走 FMA]
    F --> G[成熟 CUDA FA2 同输入及模型引擎对照]
    G --> H[真实 CUDA 符号匹配含 HMMA 的 SASS]
```

**Warp（线程束）**是一组32个一起执行的线程。此处每个线程块由128线程调为64线程；Attention 数学公式、tile、mask和分页寻址不变。保护条件只允许已研究的 SM75/FP16/14个Q头/2个KV头/64维头等配置命中，其他路径回退。实际服务 trace 确认 A/B/A 的启动线程数为128/64/128。

少用线程并不总会更快。本项目观察到每块寄存器分配下降、静态可驻留块数增加，但估计 warp occupancy 都为25%；没有把静态资源推断写成已测的硬件 stall 或利用率结论。原始实测补丁在 [patches](../patches/README.md)，固定上游版本为 `be09292f0904ae594c5eeca401a926baefb90be5`。

## 哪些结果属于自己的工作

| 工作 | 实际产出与边界 |
|---|---|
| Profiling 与选题 | 区分 Prefill/Decode、预热与 JIT；排除未形成真实收益的候选 |
| Triton 策略实现 | 有条件的2-warp补丁；官方固定 wheel 上28输入、56版本检查、392个GPU计时样本 |
| 服务集成验证 | 144条串行、单输出token的HTTP A/B/A；512/964/2001输入token延迟下降14.4%/22.7%/28.7%，q128无稳定收益 |
| 根因分析 | 实际 Triton PTX 走FMA；同一最小dot在SM80仅编译对照产生MMA；实际FA2符号匹配的SASS含272条静态HMMA |
| CUDA 工程与对照 | 修好独立SDK版本与链接布局；已有FlashInfer FA2同输入84版本检查、588计时样本；不是自己编写的Tensor Core kernel |
| 可复现性 | 固定输入与依赖、原始日志和trace、SHA256清单、离线审计、异常和源码还原记录 |

**FMA**可理解为普通乘加；**HMMA**是Turing Tensor Core的矩阵乘加指令。两条路径的实际代码生成不同，为性能差异提供了证据；算法、分块和访存也不同，不能把全部差距归因于指令类型。

CUDA 对照在 q964 的算子配对比约28.6×。另一次144条原生 `LLM.generate` A/B/A 中，512/964/2001 token墙钟耗时下降34.3%/58.9%/75.0%。**原生引擎耗时、HTTP往返延迟、算子时间是三个口径**，分别报告；没有测试并发吞吐或流式TTFT。原生q128基线漂移14.1%超出预定10%界限，完整保留并明确不宣传稳定收益。

CUDA模型对照只对这个固定64维头模型临时放开SM75后端准入，结束后精确还原文件。上游已有FlashInfer恢复及SM75警告相关工作，本项目不重复宣称发明。自己的条件策略尚未提交或合并上游PR。

## 无 GPU 复核：先从这里开始

Python 3.10+，只用标准库，不需要安装 torch、vLLM，也不需要联网。在仓库根目录完整运行：

```bash
python scripts/verify_project_evidence.py
```

脚本顺序复核六条主线：HTTP、Triton单算子、PTX、CUDA单算子、原生模型引擎、CUDA SASS。它校验原始ZIP身份和每个文件哈希、核对实际执行脚本与当前文件字节、从原始记录重算统计。归档中的Python、共享库及反汇编只被读取，不执行。输出各研究的审计JSON/CSV，以及 `results/project_verification.json`。不要用 `python -O`，审计使用断言。

通过的最终标记是 `EVIDENCE_VERIFIED_WITH_PERFORMANCE_LIMITATION`：数据与数值检查可复核，同时保留q128漂移问题。重新计算已经保存的数据，不等于在新GPU上独立重现实验。

Windows下也可用标准Python运行上述命令。当前本机已配置的WSL完整命令是：

```bash
cd /mnt/d/study/yan/xiangmu/aibushu/experiments/vllm_cuda_internship
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/verify_project_evidence.py
```

## GPU 复现入口

保持本地WSL环境与云端固定版本环境分开。RTX 3050 Ti 4GB适合学习与小算子验证；本报告T4数字不能直接套到它上面。

| 研究 | 完整 Colab 单元格文件 | 阅读报告 |
|---|---|---|
| 自己的策略：官方wheel单算子 | `cloud/run_attention_upstream_kernel_colab.py` | [固定上游报告](../results/t4_attention_upstream_e2e_20261103_summary.md) |
| 自己的策略：官方wheel HTTP | `cloud/run_attention_upstream_e2e_colab.py` | 同上 |
| Triton实际PTX | `cloud/run_attention_codegen_colab.py` | [代码生成报告](../results/t4_attention_codegen_20261103_summary.md) |
| 已有CUDA后端的28输入矩阵 | `cloud/run_attention_flashinfer_boundaries_colab.py` | [CUDA对照报告](../results/t4_attention_flashinfer_20261104_summary.md) |
| CUDA完整模型引擎A/B/A，含环境恢复 | `cloud/resume_cuda_engine_20261104_colab.py` | 同上 |
| CUDA实际符号与SASS | `cloud/run_attention_cuda_codegen_colab.py` | 同上末节 |

GPU包装单元格内嵌冻结bundle并核验哈希；先按其前置检查准备固定环境，不要运行整份历史notebook。CUDA矩阵与SASS需要匹配的独立SDK，详见报告中的恢复及链接布局单元格。`cloud/install_upstream_wheel_colab.py`用于固定官方wheel，当前新运行时可能受网络、免费额度和软件源可用性影响，不能保证永久可安装。

运行时只有临时备份不算持久保存。每轮结束下载完整ZIP到本地并运行对应审计器；本轮Nov3/4已完成本地校验，未声称云盘成功备份。额度耗尽就停止，不通过重复连接消耗时间。

## 接下来需要完成的事

核心实验初版已于2026-11-04推送到 [HULOCKED/vllm-t4-attention-lab](https://github.com/HULOCKED/vllm-t4-attention-lab) 的main分支，核验提交为 `3f30828`。个人仓库上传已完成，尚未提交或合并上游PR。下一步是理解并人工审阅补丁；没有必要为重复已有数字继续消耗免费GPU额度。

若准备向上游提代码，需先与维护者确认这种模型专用策略是否有价值和合适的集成位置，再对最终版本补官方回归覆盖、独立会话复测和人工审阅。已有证据没有覆盖所有dtype、GPU、量化、split-K、真实chunked-prefill调度或完整模型质量评测；不把实验补丁直接称为生产通用优化。
