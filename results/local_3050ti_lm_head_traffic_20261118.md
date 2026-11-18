# 单路 Decode 的 LM head 访存对照和无损权重打包

T4 的 vLLM trace 已将采样前累计 85.47 ms 的 cuBLAS GEMV 归因到 Qwen LM head。本轮在本地 RTX 3050 Ti Laptop 4 GiB、PyTorch 2.7.1+cu118、Triton 3.3.1 上检查单行投影的耗时随权重大小如何变化，并验证直接减少读取字节的实现。 [T4 归因及前一轮原型](local_3050ti_lm_head_screen_20261118.md)

## 等大小读取对照

固定 `[1,896]` 的输入与 FP16 布局，截取同一个合成权重张量，改变有效词表行数。对照 Triton kernel 读取同一片权重，每 4096 个值只写出一个 FP32 校验和。读取路径经过 L2，不强制清缓存。三条路径预热后交错计时。每组 Graph 捕获 8 次调用，测 12 次回放，5 轮取中位数。eager 对照用同一 CUDA stream 的 Event 测 96 次连续提交。核对读取校验和、eager/Graph 的投影数值及 greedy token。

| 词表行数 | FP16 权重 MiB | GEMV Graph（μs） | GEMV eager（μs） | 读取 + 归约 Graph（μs） |
|---:|---:|---:|---:|---:|
| 512 | 0.875 | 6.60 / 6.24 | 13.23 / 17.58 | 3.06 / 3.08 |
| 8,192 | 14 | 81.58 / 81.81 | 83.84 / 84.05 | 80.14 / 80.15 |
| 32,768 | 56 | 315.85 / 315.80 | 317.80 / 317.72 | 314.10 / 314.19 |
| 151,936 | 259.66 | 1,453.58 / 1,453.65 | 1,456.18 / 1,455.84 | 1,449.46 / 1,449.08 |

斜杠分隔两轮实验。完整词表的两种 Graph kernel 只相差约 **0.3%**。eager 与 Graph 的差约 **2–3 μs**。两条 Graph 曲线都随加载的权重大小接近线性增长，完整词表按张量字节数计算的有效读速约 **187 GB/s**（十进制）。有力证据指向大张量流式读取成本。这个比值使用的是逻辑权重字节数，实际 DRAM 读量、峰值带宽利用率和 stall 组成尚无硬件计数器结果。

官方旧版下载遇到传输中断。随后成功在 WSL2 启动本机现有 Nsight Compute 2026.2.1 的 Linux CLI，但采集时返回 `Nsight Compute failed to connect to the CUDA driver`。显式使用 `/usr/lib/wsl/lib` 复查仍然失败。GPU 基准可正常运行，本轮没有硬件计数器样本。NVIDIA 文档说明 WSL2 需要 Linux 工具和 Windows 主机 GPU performance counter 权限。 [NVIDIA Nsight Compute 系统要求](https://docs.nvidia.com/nsight-compute/ReleaseNotes/topics/system-requirements.html)

## 12 位无损权重格式

固定 Qwen checkpoint 的全词表权重共有 **136,134,656** 个 FP16 值，仅有 **3,884** 种不同位模式。这些位模式可用 12 位索引编码。两个值拆成一个低 16 位数组元素和一个高 8 位数组元素。Triton 融合解包、恢复 FP16、FP32 累加和输出，计算期间不展开整张 FP16 权重，也不需要主机判断回退。

评估两个解码实现。全量查表版对每个权重索引查 FP16 表。算术版为 FP16 指数 1–12、尾数低三位为零的常见值分配规则索引，使用位运算恢复。仅 1,024 种例外位模式需要查表，覆盖 **445,510 个值（约 0.33%）**。比较五种 Triton block 配置。两种格式分别在 GPU 上逐位核对全部权重，矩阵乘输出与同归约顺序的原始 Triton 结果相等，并对每种配置的 16 个随机激活核对 cuBLAS 容差及 greedy token。

| 路径 | 权重表示占用 | 完整词表投影的最快中位数 |
|---|---:|---:|
| cuBLAS 原始 FP16 | 259.66 MiB | 1.454 ms |
| Triton 原始 FP16 | 259.66 MiB | 1.453 ms |
| 12 位，全量查表 | 194.75 MiB | 1.616 ms |
| 12 位，位运算 + 少量查表 | 194.74 MiB | 2.297 ms |

表中每种路径取已测配置的最快中位数。12 位格式让权重表示变小约 **25%**，但更少的存储字节没有转化为更短的 kernel 时间。两种候选各自的最快配置仍比 cuBLAS 慢约 **11% / 58%**。结果仅对应此次布局和 kernel，尚未分解额外位运算、间接读表和线程资源开销。本轮留在离线原型，未接入服务。 [两轮读取记录](artifacts/lm_head_traffic_20261118/traffic_run1.json) · [读取复测](artifacts/lm_head_traffic_20261118/traffic_run2.json) · [全量查表](artifacts/lm_head_traffic_20261118/codebook_lut.json) · [算术解码](artifacts/lm_head_traffic_20261118/codebook_direct.json)

固定模型的嵌入与 LM head 共用 FP16 权重，本实验的压缩比例针对投影所读的表示。服务如果还保留 FP16 embedding，就要另计该压缩副本的显存。

## 复现

使用[前一轮记录的固定 Qwen 快照](local_3050ti_lm_head_screen_20261118.md#复现)，从项目根目录运行。

```bash
mkdir -p dist
python benchmarks/bench_lm_head_traffic.py --output dist/lm_head_traffic.json
python benchmarks/bench_lm_head_codebook.py \
  --model dist/qwen05b_snapshot/model.safetensors \
  --output dist/lm_head_codebook_lut.json
python benchmarks/bench_lm_head_codebook.py \
  --model dist/qwen05b_snapshot/model.safetensors --direct \
  --output dist/lm_head_codebook_direct.json
```

准备好 Nsight Compute CLI 后，可同样在 32,768 和 151,936 两档分别对 `--profile gemv` 与 `--profile read` 采集，下列为完整词表 GEMV。正式延迟仍使用无 profiler 的计时。

```bash
ncu --profile-from-start off --clock-control none --cache-control none \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed \
  python benchmarks/bench_lm_head_traffic.py --profile gemv --profile-vocab 151936
```
