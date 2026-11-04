# 固定上游 Attention 文件的 T4 验证：2026-11-03

固定 commit `be09292f0904ae594c5eeca401a926baefb90be5` 的 Attention 源文件及其精确补丁版，已在 T4 上完成 28 个合成输入的数值、实际 warp 配置和单算子计时检查。命中输入的配对加速比为 1.336～1.822×，范围外输入保持原配置。结果已下载到本地并离线审计。

**验证范围：上游单文件 + 已安装 wheel 依赖。** 本轮没有安装或构建完整上游 commit，没有运行主线服务，也没有运行官方完整测试矩阵。它是从“补丁能机械应用”推进到“这个上游文件在指定依赖下实际能正确运行”的证据，不能称为完整主线兼容性验证。

## 版本和方法

| 项目 | 固定值 |
|---|---|
| GPU | Tesla T4，SM75 |
| 环境 | Python 3.12.3 / torch 2.13.0+cu130 / Triton 3.7.1 / vLLM wheel 0.32.0 |
| 上游 Attention SHA256 | `c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da` |
| 上游补丁版 SHA256 | `328d266e634f5ab86a9f38ade365b6b6f8e8f43287b9fe0563405dbe9426e2ce` |
| 安装的 wheel 源码 SHA256 | `a1d13e015969ce0b80a1024ba9e9703bfa50481cd9aa7d8f893f6cc955e657a1` |
| 输入 | FP16，14 Q heads / 2 KV heads / head size 64，随机分页、带 stride 的布局 |

输入与[此前边界实验](t4_attention_boundaries_20261103_summary.md)相同，共 28 个，含 q1～2002、非零前缀、page16/32 和多序列回退。每个版本每个输入做 3 次 FP32 参考检查，误差标准不变：`atol=0.002, rtol=0.01`。56 个版本检查全部通过，最大 scaled error 为 0.148059（阈值 1）。逐次输出先填 NaN，并从实际 Triton kernel metadata 核对 num_warps。

每个输入各版本捕获 8 次调用的 CUDA Graph，预热后进行 7 轮随机交错顺序计时，每样本重放 2 次，以 CUDA Event 时间除以 16 得每次调用微秒；合计 392 个原始样本。加速比为逐轮 baseline/candidate 比值的中位数。每完成一组保存检查点，安装源码从始至终不变。

## 代表性结果

| q | 已有 prefix | page | 原版 μs | 补丁版 μs | 配对加速比 |
|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 16 | 187.654 | 108.448 | 1.728× |
| 256 | 0 | 16 | 442.640 | 332.354 | 1.336× |
| 512 | 0 | 16 | 787.296 | 504.500 | 1.557× |
| 964 | 0 | 16 | 2607.350 | 1609.992 | 1.620× |
| 2001 | 0 | 16 | 10828.180 | 6484.360 | 1.670× |
| 128 | 2048 | 16 | 1618.478 | 964.460 | 1.683× |
| 964 | 2048 | 16 | 13063.642 | 7893.284 | 1.656× |
| 2001 | 2048 | 16 | 32504.974 | 19520.897 | 1.666× |
| 128 | 127 | 32 | 181.838 | 99.832 | 1.822× |
| 964 | 2048 | 32 | 13161.102 | 7906.944 | 1.665× |

q1/64/127/2002 与多序列回退都实际使用原来的 4 warps；其配对比值约 0.998～1.001×。其他输入按原保护条件命中 2 warps。没有更改 query 下限或上限，没有因为诊断数据而扩大保护范围。

这是本轮内部配对比较。新旧运行时的绝对耗时存在变化，不能把不同实验的绝对时间直接相除来宣称上游回归或改进。q128 的单算子收益不改变此前 HTTP 短请求无稳定收益的结论。

## 核心含义与限制

```mermaid
flowchart LR
    A[固定上游 commit 的 Attention 文件] --> B[原版与精确补丁版]
    B --> C[56 个版本数值与 launch 检查通过]
    C --> D[392 个 GPU 时间样本已审计]
    D --> E[单文件 GPU 验证完成]
    E -. 尚需独立完成 .-> F[完整上游依赖与服务集成]
```

大白话：这次确实跑了上游那份算子文件，但它调用的其他 vLLM 模块仍来自 0.32.0 wheel。验证到了“这份文件在这个组合里可用”，还没有验证“整个上游版本可部署并有相同服务收益”。

这些 fixture 没有传入 split-K scratch buffers，因此走 2D 路径；q1 也只验证 2D fallback。此前静态评审发现的主线 3D/split-K 路由及 reduce_segments 改动，不属于本轮回归覆盖。BF16、量化、其他头配置、其他 GPU、真实 chunked-prefill 调度、并发吞吐与流式 TTFT 也未覆盖。本轮没有新增 HTTP 结果，旧版的 28.4% HTTP 延迟下降不能贴到主线版本上。

## 证据与复核

原始 [evidence.zip](artifacts/attention_upstream_file_20261103/evidence.zip)：62410 bytes，SHA256：

`d0d34b44e99fa705557910ad4f441dcb4639c5d87ce2a38a9b29a0839331ec62`

[audit.json](artifacts/attention_upstream_file_20261103/audit.json) 验证 11 个归档文件、10 个内部清单项、5 个本地执行脚本、3 份源码身份，重新计算全部数值摘要、实际 launch 和计时统计。[gpu_samples.csv](artifacts/attention_upstream_file_20261103/gpu_samples.csv) 包含 392 个原始计时。归档还包含 198 项运行依赖版本清单；审计不执行归档 Python。

由于新运行时云盘授权失败，本轮使用 `/content/attention_upstream_file_local_backup`，完成后通过网页导出链接取回本地并核验。**本轮未完成云盘持久备份**；`/content` 中显示的 backup PASS 仅代表运行时内文件复制与 ZIP 校验成功。持久证据为上述本地 ZIP。前几轮云盘与本地数据保持不变。

在 WSL 内完整复核，无需 GPU：

```bash
cd /mnt/d/study/yan/xiangmu/aibushu/experiments/vllm_cuda_internship
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/analyze_attention_upstream_file_evidence.py \
  --archive results/artifacts/attention_upstream_file_20261103/evidence.zip \
  --expected-sha256 d0d34b44e99fa705557910ad4f441dcb4639c5d87ce2a38a9b29a0839331ec62 \
  --output-dir results/artifacts/attention_upstream_file_20261103
```

固定来源、补丁应用与撤销记录见[上游评审](t4_attention_upstream_review_20261102.md)。后续进入完整上游依赖适配与集成设计，若实际修改候选或支持范围，仍需验证新版本。本次没有发布 GitHub 内容，也没有替用户提交 DCO sign-off。
