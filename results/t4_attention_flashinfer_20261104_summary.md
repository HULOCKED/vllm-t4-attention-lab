# T4：同输入 CUDA FA2 与 Triton Attention 对照

匹配的 CUDA 13.0 工具链已跑通，FlashInfer `fa2` 的分页 Attention 在本项目同样的输入布局上通过数值验证。先做 q128/q964 探针，再扩展到已有 28 个输入；三种实现共 **84 个版本检查、588 个交错 GPU 时间样本**全部通过，证据已保存本地并离线重算。

本轮比较的是成熟 CUDA 后端与当前 Triton 路径的单算子性能。FlashInfer 是已有开源实现，本项目没有把它当成自己的 kernel 代码贡献；这些结果也不能直接写成服务或吞吐加速。

## 条件与方法

- Tesla T4 / SM75，vLLM 官方固定 commit `be09292f0` wheel，torch `2.14.0+cu130`，Triton `3.8.0`，FlashInfer `0.7.2.post1`。
- FP16、14 Q heads / 2 KV heads / head size 64。三种实现读取同一 query、同一带 stride 的分页 K/V、同一随机 block table，并写同形状的 output。没有单独给 CUDA 实现更有利的连续布局。
- 对照为原版 Triton、已验证的条件保护 2-warp 策略、FlashInfer `BatchPrefillWithPagedKVCacheWrapper(backend="fa2", kv_layout="NHD")`。
- 每版本每输入 3 次 FP32 参考校验，输出先填 NaN；标准保持 `atol=0.002, rtol=0.01`。CUDA 28 个输入的最大 scaled error 为 0.159608，小于阈值 1。
- 每版本捕获 8 次调用的 CUDA Graph，7 轮随机交错，每样本重放 2 次，用 CUDA Event 时间除以 16 得每次调用微秒。FlashInfer planning、首次 JIT 与 Python 调用开销都不进入图重放计时。

输入包含 q1～2002、非零 KV 前缀、page16/32 及多序列。这里的 q1 仍是 FA2 Prefill API 和未传 split-K scratch 的 Triton 2D 对照，不能宣称覆盖 vLLM 的所有 Decode 路由。

## 结果

先导探针的 q128/q964：原版 Triton 中位数约 214.170/2822.848 μs，2-warps 约 121.300/1727.328 μs，CUDA FA2 约 28.704/98.570 μs；原版/CUDA 的逐轮配对加速比中位数为 7.456×/28.695×。

扩展矩阵使用新的固定 seed，代表性数据如下。配对加速比从逐轮原版/CUDA 比值计算，可能与两个中位数直接相除不同。

| q | prefix | page | 原版 Triton μs | 条件 2-warps μs | CUDA FA2 μs | 原版/CUDA 配对加速比 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 16 | 152.570 | 86.708 | 21.082 | 7.252× |
| 256 | 0 | 16 | 257.228 | 188.418 | 82.500 | 3.116× |
| 512 | 0 | 16 | 845.152 | 543.844 | 39.304 | 21.495× |
| 964 | 0 | 16 | 2815.690 | 1715.180 | 98.452 | 28.600× |
| 2001 | 0 | 16 | 11682.980 | 6959.522 | 276.000 | 42.328× |
| 128 | 2048 | 16 | 1753.246 | 1022.846 | 71.418 | 24.556× |
| 964 | 2048 | 16 | 14181.962 | 8555.820 | 374.548 | 37.859× |
| 2001 | 2048 | 16 | 35064.373 | 20965.319 | 733.866 | 47.705× |

短输入的耗时与波动不随 q 严格单调，不能把最大观测值当作普遍收益，也不把不同运行之间绝对时间相除。完整 28 个输入、每轮顺序及所有原始样本在审计包中。

```mermaid
flowchart LR
    A[同一 FP16 分页输入] --> B[原版 Triton FMA 路径]
    A --> C[条件 2-warps Triton]
    A --> D[成熟 CUDA FA2 实现]
    B --> E[统一 FP32 参考及交错图计时]
    C --> E
    D --> E
    E --> F[算子层仍有明显后端差距]
```

结合[此前实际 PTX](t4_attention_codegen_20261103_summary.md)，可以说明当前 Triton FMA 路径的 warp 调优仍留下较大优化空间。CUDA 与 Triton 的算法调度、tiling、工作划分等也不同，不能把全部时间差唯一归因于某一种指令，更不能把 kernel 比值直接代入 HTTP 延迟。

## 工具链问题如何解决

第一次 CUDA 编译失败是 nvcc 13.4 与 runtime 13.0 头文件混用。新建 `/content/cuda_toolchain_130`，分别固定 nvcc/CRT/NVVM 13.0.88、runtime 13.0.96、CCCL 13.0.85，保留原 vLLM 环境包版本。CUDA headers / cooperative groups 的 SM75 cubin 编译成功。

下一次编译走到了链接阶段：NVIDIA Python wheel 把 runtime 放在 `lib/libcudart.so.13`，FlashInfer 构建命令查找 `lib64` 和无版本名 `libcudart.so`。只在独立 SDK 内添加正确的链接别名，随后 C++ 共享库链接探针成功，FA2 实际编译、加载及数值检查通过。没有屏蔽编译器检查或放宽误差阈值。

完整恢复单元格为 `cloud/resume_cuda130_20261104_colab.py`，链接布局检查为 `cloud/fix_cuda130_layout_colab.py`。二者之后再运行对应的 `run_attention_flashinfer_*_colab.py` 完整单元格。报告中的 `nvidia-cuda-nvcc=13.4.92` 是 vLLM 环境安装清单；真正用于此次编译的是独立 SDK 的 nvcc 13.0.88，实际命令、路径和版本记录都保存在包内。

## 原始证据

| 包 | bytes | SHA256 |
|---|---:|---|
| [本轮环境安装](artifacts/attention_cuda_resume_20261104/environment.zip) | 7131 | `49f8dc7bd86319a435fae9c52c9901911c4c95270b3f73b9d2b4ae94fabbf888` |
| [CUDA 探针](artifacts/attention_flashinfer_probe_20261104/evidence.zip) | 59421 | `3bf264f2018bfb1dae9c5262352c83ea8bc6eaa8f16027f0d4f3844d3821b36d` |
| [CUDA 边界矩阵](artifacts/attention_flashinfer_boundaries_20261104/evidence.zip) | 80166 | `fc2fa572e41981f45cab722de1dacd0ec4195830619205400efd24118805c6a1` |

两个 GPU 实验的本地 `audit.json`、`gpu_samples.csv` 重新核对文件清单、实际执行脚本、数值标准、计时顺序和每轮统计。审计不执行 ZIP 中代码。链接阶段失败包保留为 `artifacts/attention_cuda_resume_20261104/attempt2_linker_layout.zip`，SHA256 `049bf7dc1e25ad4ad1c24035e0e1a7754c453cce243d80ce4923a22ef2348df5`。

无 GPU 离线重算：

```bash
cd /mnt/d/study/yan/xiangmu/aibushu/experiments/vllm_cuda_internship
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/analyze_attention_flashinfer_probe.py \
  --archive results/artifacts/attention_flashinfer_boundaries_20261104/evidence.zip \
  --expected-sha256 fc2fa572e41981f45cab722de1dacd0ec4195830619205400efd24118805c6a1 \
  --output-dir results/artifacts/attention_flashinfer_boundaries_20261104 --study boundaries
```

本轮单算子未修改 vLLM 安装源码。固定上游的 FlashInfer SM75 admission 尚未开放，现有上游 PR #55380 已在处理，不作为本项目的新恢复功能 PR。

## 接续：完整模型的原生引擎 A/B/A

随后在另一个新运行时完成原生 `LLM.generate` 对照。模型、revision、FP16、12组英/中文/代码 token-ID 输入固定；每阶段两轮预热、16-token decode smoke、48次正式请求。每次串行生成1个token，统计同步 `LLM.generate` 的墙钟耗时。**这是原生引擎指标，与此前 HTTP 往返耗时及流式 TTFT 分开。**

A1/A2 显式选择原版 `TRITON_ATTN`，B 显式选择 `FLASHINFER`。仅在这个固定 head size 64 模型的 B 子进程中临时允许 SM75 admission，实验结束恢复文件；该改动沿用已有上游恢复方向，不意味着支持任意 SM75 模型。采样开关 `VLLM_USE_FLASHINFER_SAMPLER=0` 在三个阶段一致。

| 输入 token | A1 ms | CUDA B ms | A2 ms | 加速比 | 延迟下降 | A2/A1 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 26.777 | 21.022 | 30.549 | 1.363× | 26.7%，基线漂移超限 | 1.141 |
| 512 | 42.808 | 28.873 | 45.103 | 1.522× | 34.3% | 1.054 |
| 964 | 105.698 | 44.277 | 109.831 | 2.434× | 58.9% | 1.039 |
| 2001 | 348.244 | 88.984 | 362.838 | 3.996× | 75.0% | 1.042 |

加速比使用 A1/A2 各自中位数的算术平均作为对照。q128 的基线漂移约14.1%，超过离线审计设置的10%质量界限，故**不把该行作为稳定性能结论**。不删除这批记录，也不把全长度稳定性标成通过。512/964/2001 的基线漂移约3.9%～5.4%；仍只是这一条件下的观测，不等于统计显著性或并发吞吐测试。

144 个正式输出，以及预热和16-token smoke 的 token ID 跨阶段一致。选中token logprob最大绝对差为0.002444，低于0.01；不声称全词表 logits 完全一致或已完成模型质量评测。三阶段日志确认真实后端选择，预热结束至最后正式请求标记之间没有 JIT warning 或 ERROR。暂改的 FlashInfer 后端文件已精确还原。

驱动导出的 `status=PASS` 表示执行及其数值检查通过；[离线审计](artifacts/attention_cuda_engine_20261104/audit.json)另外明确记录 `baseline_drift_within_10_percent=false`，不能合并成“所有性能质量检查通过”。

引擎[原始包](artifacts/attention_cuda_engine_20261104/evidence.zip)：106731 bytes，SHA256 `95cc621aff713f58f7ac8a3ca3779fe2b91f667bee5bef4e37bb1ad595d78e76`；离线核验15个文件，并重算144条[原生引擎计时](artifacts/attention_cuda_engine_20261104/engine_latency.csv)。该运行时的独立[环境安装报告](artifacts/attention_cuda_resume_20261104/engine_environment.zip)为7132 bytes，SHA256 `b66b80678671fa267be027be17b6ef52d492963397e82bebb715a9acabbd1e0a`。

```bash
cd /mnt/d/study/yan/xiangmu/aibushu/experiments/vllm_cuda_internship
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/analyze_attention_cuda_engine.py \
  --archive results/artifacts/attention_cuda_engine_20261104/evidence.zip \
  --expected-sha256 95cc621aff713f58f7ac8a3ca3779fe2b91f667bee5bef4e37bb1ad595d78e76 \
  --output-dir results/artifacts/attention_cuda_engine_20261104
```

这里更大的模型收益来自选择已有 CUDA 后端及修好其运行环境；与此前本项目2-warp策略在现有 Triton 路径中的约28.7% HTTP延迟下降，属于两条具体、不同的证据。不能把 CUDA 后端本身的实现归于本项目，也不把原生引擎的75.0%数值贴到 HTTP 或吞吐量上。

## 实际执行的 CUDA kernel 与 SASS 对应

随后对同布局 q964、prefix0、page16 的 FA2 调用采集实际 GPU trace，并对已加载的 SM75 共享库执行 `cuobjdump --dump-sass`，使用 `c++filt` 解码函数名。离线审计重新解析全部104个函数，将 trace 中唯一的 `BatchPrefillWithPagedKVCacheKernel` 与二进制中同名函数精确对应；该函数包含 **272 条静态 `HMMA` 指令**。共享库、原始及解码后的 SASS、trace、实际脚本均已保存在完整归档中。

这一证据比“库中某处含 Tensor Core 指令”更具体：本次实际启动的 kernel 对应的函数中确实含 Turing Tensor Core 指令。它仍不能给出动态执行次数、Tensor Core 利用率或将全部性能差距归因于 HMMA；算法、分块、调度及访存也有差异。该次 FP32 参考校验 max_abs_error 为0.000926256、scaled_error为0.100440，小于阈值1；安装源码保持不变。

```mermaid
flowchart LR
    A[T4 实际 Triton Attention PTX] --> B[FMA；无 MMA]
    C[T4 实际 FA2 GPU trace] --> D[精确匹配 SM75 SASS 函数]
    D --> E[272 条静态 HMMA]
    B --> F[解释后端差异的一部分]
    E --> F
    F --> G[性能仍由同输入计时与引擎 A/B/A 验证]
```

[完整 SASS 证据](artifacts/attention_cuda_codegen_20261104/evidence.zip)：9417285 bytes，SHA256 `85098a8b5e2ff1e5e693ebfa436fdb5dbf8df0f4db16297cee35a6e0b02b57db`。[审计结果](artifacts/attention_cuda_codegen_20261104/audit.json)校验9个成员；[匹配函数摘录](artifacts/attention_cuda_codegen_20261104/matched_sass_excerpt.txt)保留函数名与前8条 HMMA，完整反汇编位于 ZIP 内。首次诊断仅因 cuobjdump 不支持 `--demangle` 失败，失败包单独保留，没有覆盖。

```bash
python scripts/analyze_attention_cuda_codegen.py \
  --archive results/artifacts/attention_cuda_codegen_20261104/evidence.zip \
  --expected-sha256 85098a8b5e2ff1e5e693ebfa436fdb5dbf8df0f4db16297cee35a6e0b02b57db \
  --output-dir results/artifacts/attention_cuda_codegen_20261104
```
