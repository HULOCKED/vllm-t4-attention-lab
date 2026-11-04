# 固定上游官方 wheel：T4 算子与服务验证

commit `be09292f0904ae594c5eeca401a926baefb90be5` 的官方预编译 wheel 已在独立环境完成正确性、单算子计时和真实服务 A/B/A。受保护的 `num_warps=2` 候选在 512/964/2001 输入 token 时，HTTP 中位延迟分别下降 **14.4% / 22.7% / 28.7%**；28 个合成输入的命中算子约快 **1.36～1.79×**。全部原始证据已下载到本地并离线审计，服务源码已还原。

这是完整 vLLM 服务使用固定上游官方 wheel 的验证，区别于[此前的单文件实验](t4_attention_upstream_file_20261103_summary.md)。它不是从源码构建，也不等于官方完整回归测试或通用配置适配。

## 固定条件

| 项目 | 本轮值 |
|---|---|
| GPU / 驱动 | Tesla T4，SM75，15 GiB / 580.82.07 |
| Python | 3.12.3，独立 `/content/vllm_upstream_be09292/.venv` |
| vLLM | `0.33.0rc1.dev477+gbe09292f0`，来自固定 commit 官方 wheel 索引 |
| torch / Triton / transformers | `2.14.0+cu130` / `3.8.0` / `5.22.1` |
| 模型 | Qwen/Qwen2.5-0.5B-Instruct，revision `7ae557604adf67be50417f59c2c2f167def9a775` |
| 服务 | FP16、TRITON_ATTN、block size 16、max length 2048、prefix caching 关闭 |
| 策略 | 与上游单文件实验同一候选；不改 Attention 算术、tiling、遮罩、分页寻址或保护范围 |

安装报告记录了官方 commit wheel URL、包版本、Attention SHA、199 项依赖和 custom op/CUDA 检查；`uv pip check` 通过。两次实验记录的全部依赖与安装报告一致。官方来源见[固定 commit wheel 索引](https://wheels.vllm.ai/be09292f0904ae594c5eeca401a926baefb90be5/cu130/vllm/)。

原版 Attention SHA256：`c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da`。候选 SHA256：`328d266e634f5ab86a9f38ade365b6b6f8e8f43287b9fe0563405dbe9426e2ce`。实际测试的[上游补丁](../patches/vllm_be09292f0_sm75_attention_warps2.patch)已从服务证据导出，应用后逐字节等于候选，反向应用后逐字节等于原版。

## HTTP A/B/A

指标为预热后的**完整非流式 HTTP 往返耗时**：并发 1，每请求生成 1 token。英、中文、代码三类固定 token-ID 输入，各有 128/512/964/2001 四种长度，每个组合重复 4 次，每阶段共 48 条正式请求。三阶段输入及随机顺序相同。

每阶段先完成 12 次预热、16-token decode smoke、一次短 profile，再做 12 次预热，最后计时。Profiler 在正式计时前已停止。统计中的对照是 A1 与 A2 各自中位数的算术平均，加速比为对照/B，延迟下降为 `1 - B/对照`。

| 输入 token | A1 ms | B ms | A2 ms | 加速比 | 延迟下降 |
|---:|---:|---:|---:|---:|---:|
| 128 | 33.180 | 33.060 | 34.752 | 1.027× | 2.7%，不作为稳定收益 |
| 512 | 45.686 | 39.943 | 47.613 | 1.168× | 14.4% |
| 964 | 109.455 | 84.755 | 109.919 | 1.294× | 22.7% |
| 2001 | 348.620 | 249.799 | 352.241 | 1.403× | 28.7% |

512/964/2001 在三类内容中均观察到中位数收益；2001 的逐内容加速比为 1.394～1.408×。128 token 的英文约 0.996×，总体样本范围明显重叠，中文 A1/A2 也有较大漂移，仍不宣传短请求加速。各长度汇总的 A2/A1 漂移为 0.4%～4.7%，处于预设 10% 范围内；这不构成统计显著性证明。`independent_session=False` 保留，不标为受控的跨会话独立复现。

## 数值与实际执行路径

服务前的 8 组 FP32 参考/launch 检查通过，最大 scaled error 约 0.1322，阈值 1。CPU 保护条件的 29 个用例通过，AST 与此前候选一致。

144 个正式请求，加上预热、profile 与 decode smoke 的 token ID，跨三阶段完全一致；选中 token logprob 最大绝对差为 0，允许阈值 0.01。不是全词表 logits 对齐或模型质量评测。

三份真实服务 trace 各有 24 次 Attention GPU 调用，确认实际 block 线程数为 128/64/128。以下字段来自 q964 服务探针：

| trace 资源字段 | A1 / A2 | B |
|---|---:|---:|
| threads/block | 128 | 64 |
| registers/thread | 210 | 236 |
| allocated registers/block | 27648 | 15360 |
| shared bytes/block | 12288 | 12288 |
| 静态 active blocks/SM | 2 | 4 |
| 估计 warp occupancy | 25% | 25% |

```mermaid
flowchart LR
    A[固定上游 wheel 与新依赖] --> B[同一候选 4 warps → 2 warps]
    B --> C[每 CTA 总寄存器分配下降]
    C --> D[静态可驻留 CTA 2 → 4]
    D -. 机制解释仍需硬件计数器 .-> E[长请求 HTTP 延迟下降]
```

大白话：线程组缩小后，单个线程用的寄存器更多，但整组占用更少，静态资源模型因此允许放下更多组。估计驻留 warp 数仍为 8，不能说 warp occupancy 翻倍。尚无 Nsight 硬件计数器证明实际驻留、带宽或 stall 的变化。

三阶段日志各有 74 个成功 completion，正式计时段没有 JIT warning 或 ERROR。首次 JIT warning 均发生在预热。B 与 A2 在全部 74 个响应结束、收到本轮 SIGTERM 且开始 abort teardown 后，记录了 `AsyncLLM output_handler failed / EngineDeadError`；原始日志与审计保留这些关闭阶段错误，不能声称全日志无 ERROR。服务原版 A2 也出现该现象，当前证据支持将其归于本轮停止流程，不支持把它认定为候选计算故障。之后源码还原、下一阶段启动和单算子实验均成功。

## 同一 wheel / 新编译器的单算子结果

复用了冻结的 28 个合成输入，包括 q1～2002、11 个命中的非零前缀、page16/32 和多序列回退。原版与候选共 56 个版本检查全部通过；每项按原标准重复 3 次 FP32 参考校验，逐次填 NaN，并核对实际 num_warps。最大 scaled error 为 0.148059，`atol=0.002, rtol=0.01`。

每版本捕获 8 次调用的 CUDA Graph，7 轮随机交错计时，每样本重放 2 次，CUDA Event 时间除以 16 得每次调用微秒。共 392 个原始时间样本；配对加速比为逐轮原版/候选比值的中位数。

| q | prefix | page | 原版 μs | 候选 μs | 配对加速比 |
|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 16 | 213.964 | 120.916 | 1.773× |
| 256 | 0 | 16 | 303.530 | 223.350 | 1.362× |
| 512 | 0 | 16 | 844.886 | 540.934 | 1.563× |
| 964 | 0 | 16 | 2813.160 | 1709.652 | 1.646× |
| 2001 | 0 | 16 | 11697.742 | 6923.098 | 1.689× |
| 964 | 2048 | 16 | 14101.062 | 8429.588 | 1.673× |
| 2001 | 2048 | 16 | 35075.516 | 20711.176 | 1.693× |
| 128 | 127 | 32 | 188.224 | 105.012 | 1.791× |

范围外 q1/64/127/2002、多序列实际保持 4 warps，配对比值约 0.999～1.005×。安装源码在此实验中从未改变。不同实验之间的绝对时间不直接相除；上面的 kernel 加速比来自本轮内部配对，HTTP 加速比来自本轮服务 A/B/A。

## 证据、复核与范围

| 本地原始包 | bytes | SHA256 |
|---|---:|---|
| [环境安装](artifacts/attention_upstream_env_20261103/evidence.zip) | 7130 | `6319f448365469d7f6a1c39afd4250263c3b97bc6b3bd03f83f9982e0f0c76ff` |
| [服务 A/B/A](artifacts/attention_upstream_e2e_20261103/evidence.zip) | 274753 | `8c32f3473cfec526f1b06a8e4034ff397fb9d6217cc1a865a4aef6666107ab84` |
| [单算子](artifacts/attention_upstream_kernel_20261103/evidence.zip) | 62974 | `ec2f78167c34c5d6a3c4aaa74107786171046101fa6b846ce98b9062625b3a52` |

[服务审计 JSON](artifacts/attention_upstream_e2e_20261103/audit.json)核验 25 个归档文件及 6 个本地执行脚本，并重算 144 条[HTTP 原始计时](artifacts/attention_upstream_e2e_20261103/http_latency.csv)、输出、真实 GPU trace 与日志区间。[算子审计 JSON](artifacts/attention_upstream_kernel_20261103/audit.json)核验 11 个归档文件及 5 个执行脚本，重算 392 条[GPU 原始计时](artifacts/attention_upstream_kernel_20261103/gpu_samples.csv)，并交叉确认与服务实验的 wheel、全部依赖完全一致。审计不执行归档 Python。

本轮云盘授权未成功，使用运行时内备份后立即经网页下载到上述本地目录并验证哈希。**没有把 `/content` 当作持久备份，也没有声称本轮已保存到云盘。** 操作单元格与复现实验说明见[运行说明](../cloud/attention_upstream_e2e_study.md)。

在 WSL 中完整复核，不需要 GPU：

```bash
cd /mnt/d/study/yan/xiangmu/aibushu/experiments/vllm_cuda_internship
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/analyze_attention_upstream_e2e_evidence.py \
  --archive results/artifacts/attention_upstream_e2e_20261103/evidence.zip \
  --expected-sha256 8c32f3473cfec526f1b06a8e4034ff397fb9d6217cc1a865a4aef6666107ab84 \
  --environment-archive results/artifacts/attention_upstream_env_20261103/evidence.zip \
  --output-dir results/artifacts/attention_upstream_e2e_20261103
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/analyze_attention_upstream_kernel_evidence.py \
  --archive results/artifacts/attention_upstream_kernel_20261103/evidence.zip \
  --expected-sha256 ec2f78167c34c5d6a3c4aaa74107786171046101fa6b846ce98b9062625b3a52 \
  --serving-audit results/artifacts/attention_upstream_e2e_20261103/audit.json \
  --output-dir results/artifacts/attention_upstream_kernel_20261103
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/export_attention_upstream_patch.py
```

本轮覆盖 T4、FP16、14 Q heads / 2 KV heads / head size 64 的受保护 2D 路径。未覆盖官方完整测试矩阵、其他 GPU、BF16、量化、真实 chunked-prefill 调度、split-K/3D、多并发吞吐、流式 TTFT 或全词表 logits。源码已还原，本轮服务均已停止。没有发布 GitHub 内容、创建 PR 或代替用户签署 DCO。

![本轮 Colab 单算子验证及导出完成](artifacts/attention_upstream_kernel_20261103/colab_completed.png)
