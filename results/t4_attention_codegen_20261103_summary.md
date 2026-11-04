# T4 Attention 的编译器根因：实际 PTX 检查

本页保留2026-11-03的代码生成证据和当时CUDA编译失败进度。后续CUDA算子、原生引擎与实际SASS验证已完成，见[2026-11-04对照报告](t4_attention_flashinfer_20261104_summary.md)；下文“尚无CUDA性能结论”仅描述本轮历史范围。

在已经验证的上游官方 wheel 环境中，原版和 2-warp 候选的实际 `kernel_unified_attention` 均没有生成 Tensor Core 的 `mma.sync` / `wmma.mma` 指令，使用的是 FP32 FMA。一个相同 FP16 `tl.dot` 的控制探针，在 SM75 生成 FMA，而只改变编译目标为 SM80 后生成 `mma.sync`。**SM80 控制仅编译，未在 T4 执行。**

这补充了之前分析的本质：2 warps 优化了当前 FMA 路径的执行配置，但没有恢复 Tensor Core 矩阵乘。此前 28.7% 的服务收益是相对于固定原版的有效实测结果，不能因此推断已经接近 T4 的最优 Attention 性能。

## 自有实验证据

GPU 为 Tesla T4，vLLM `0.33.0rc1.dev477+gbe09292f0`，torch `2.14.0+cu130`，Triton `3.8.0`。Attention 使用与此前同样的 FP16、14 Q / 2 KV heads、head size 64、page16、带 stride 的随机分页输入；q964、prefix0。原版与候选源码 SHA 与[完整服务实验](t4_attention_upstream_e2e_20261103_summary.md)一致。

| 编译对象 | 目标 | 实际执行 | `mma.sync` | `wmma.mma` | FP32 FMA |
|---|---:|---|---:|---:|---:|
| 原版 Attention，4 warps | SM75 | 是 | 0 | 0 | 518 |
| 候选 Attention，2 warps | SM75 | 是 | 0 | 0 | 1036 |
| 最小 FP16 `tl.dot` | SM75 | 是 | 0 | 0 | 64 |
| 同一最小 `tl.dot` | SM80 | 否，仅编译 | 2 | 0 | 0 |

这些是去掉注释后的 **PTX 静态指令出现次数**，不是动态执行次数、FLOPs 或吞吐。2-warp 的静态 FMA 更多，不代表总计算量翻倍：线程分工和展开后的指令布局也变了。不能用这张表代替硬件计数器或内核耗时。

实际 Attention 输出与 FP32 参考的最大绝对误差为 0.001014、scaled error 为 0.132195，均满足既定 `atol=0.002, rtol=0.01`。最小 SM75 dot 通过与 FP32 matmul 的误差检查。源码从未被修改，SM80 kernel 不加载或运行；其 `registers=null` 明确表示没有设备加载后的寄存器读数。

```mermaid
flowchart TD
    A[T4 硬件具有 Tensor Core] --> B[当前 Triton 对 SM75 的 tl.dot 降低路径]
    B --> C[实际 PTX 为 FMA，没有 MMA]
    C --> D[4 → 2 warps 改善现有路径]
    C --> E[仍需 CUDA Attention 基线判断更大的优化空间]
    D --> F[已验证的约 28.7% 长请求延迟下降]
```

大白话：显卡有专门做矩阵乘的“加速车道”，但这次编译出的 Attention 没走那条车道。减少线程组是在现有车道里调度得更好；接下来应比较能走 CUDA 矩阵乘路径的成熟实现，避免只在当前路径上继续微调。

## 上游来源与重复工作检查

只读检索发现，上游已经有人报告了这个问题：[vLLM #60821](https://github.com/vllm-project/vllm/issues/60821)。进一步读取原始编译器改动 [Triton #5066](https://github.com/triton-lang/triton/pull/5066)，其 `AccelerateMatmul.cpp` 明确在 `computeCapability < 80` 时拒绝 MMA 并回退 FMA，合并于 2024-11-05。本轮不是只转述 issue，而是对本项目正在运行的 kernel 做了上述 PTX 复核。

[vLLM #61015](https://github.com/vllm-project/vllm/pull/61015) 已处理相关提示信息；[vLLM #55380](https://github.com/vllm-project/vllm/pull/55380) 正在恢复 SM75 的 FlashInfer 支持。2026-11-03 查询时这两个 PR 尚未合并。本项目不另开重复的“警告缺失”或“恢复 FlashInfer”PR。窄范围 warp 配置实验可作为独立证据，但是否适合加入通用上游策略仍需评审。

原始公开检索结果与 PR JSON 位于 `artifacts/upstream_regression_20261103/`。这是初步重复工作筛查，不代表通过完整 `/pr-checklist` 或已经具备提交资格。没有发送评论、issue 或 PR。

## CUDA 对照的进度

已准备同一输入、同一输出张量上的 FlashInfer `fa2` 分页 Prefill 对照，当前仅探测 q128/q964；没有改 vLLM 的后端选择或源码。首次尝试在编译期失败：环境安装的 nvcc 为 13.4.92，CUDA runtime 头文件来自 13.0，CCCL 报 `CUDA compiler and CUDA toolkit headers are incompatible`。这是编译器/头文件版本混用，不能当成 FlashInfer 数值或性能失败。

已准备把匹配的 CUDA 13.0 编译器、CRT、NVVM、runtime 与 CCCL 安装到独立目录的完整单元格，保留原先 vLLM 环境及其冻结证据。[SDK 安装检查](../cloud/install_cuda130_toolchain_colab.py)会先编译包含 CUDA runtime / cooperative groups 的 SM75 cubin，成功后才继续 CUDA Attention 对照。**本报告没有 FlashInfer 性能结论，也没有新的服务收益。**

## 归档与离线复核

[成功原始包](artifacts/attention_codegen_20261103/evidence.zip)：118847 bytes，SHA256：

`f64aa69b893fb1b34bd002b880d0dc49ae3535355b68d24f835e12ea2f50b164`

[审计 JSON](artifacts/attention_codegen_20261103/audit.json)逐项核验 16 个归档文件、15 个内部清单项、两个本地执行脚本，重新统计四份 PTX 的指令并校验输出记录。归档同时保存 PTX、TTGIR 和输入版本对应的 Attention 源码。审计不执行归档代码。

首次 probe 因“只编译的控制对象没有 `n_regs` 属性”在记录阶段报错，失败包 `attempt1_failed.zip` 保留，SHA256 为 `aa478a23f88f6aa7407d9e8e11c5a685e616d826464ffe0599adf455fdaa7910`。修正读取方式为允许缺省寄存器值后，第二次实际运行通过；没有删改失败证据或改变运算。

CUDA 对照的首次编译失败包位于 `artifacts/attention_flashinfer_probe_20261103/attempt1_toolchain_mismatch.zip`，54826 bytes，SHA256 为 `e7aefe98107a7644b83aa5be60325ca4b6fa652b387e11588d293395717063df`。其中包含完整 Ninja 错误、包版本、SDK 路径与执行脚本。

以上证据已从运行时下载到本地并核验，不依赖云盘。无 GPU 复核：

```bash
cd /mnt/d/study/yan/xiangmu/aibushu/experiments/vllm_cuda_internship
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/analyze_attention_codegen_evidence.py
```
