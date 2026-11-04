# T4 Attention 清理版复测：2026-11-01

去掉逐 shape 日志和全局集合后的具体源码版本，已完成 GPU 正确性、真实服务启动参数核验和 A/B/A。2001 输入 token 的 HTTP 延迟由约 330 ms 降至 236 ms，下降 28.4%；128 token 未形成稳定收益。

## 版本与实验条件

| 项目 | 固定值 |
|---|---|
| GPU | Tesla T4，SM75，15 GiB |
| 软件 | vLLM 0.32.0 / torch 2.13.0+cu130 / Triton 3.7.1 |
| 模型 | Qwen/Qwen2.5-0.5B-Instruct |
| 模型 revision | `7ae557604adf67be50417f59c2c2f167def9a775` |
| 原版源码 SHA256 | `a1d13e015969ce0b80a1024ba9e9703bfa50481cd9aa7d8f893f6cc955e657a1` |
| 清理版源码 SHA256 | `97ad1c1e80c912818edaa8035892a0b70477d06218985ef429ae74d45d31ddf4` |
| 测量指标 | 预热后的非流式 HTTP 往返延迟，并发 1、输出 1 token |
| 请求 | 英文、中文、代码 × 128/512/964/2001 token，共 12 个固定 token-ID case |
| 样本 | 每 case 每阶段 4 次；每长度每阶段 12 次；三阶段合计 144 次 |

每阶段启动新服务，使用同一组输入与请求顺序，关闭 prefix caching。先预热全部 case、执行 16-token Decode smoke，再短暂启用 profiler 确认真实服务的启动配置；停止 profiler 并再次预热后才计时。原始数据包含请求起止时间与完整服务命令。

这是新一轮清理版复测。冻结驱动中的 `independent_session=False` 字段保留原样，本报告不据此宣称完成了受控的跨会话硬件独立复现。

## 端到端结果

各列为样本中位数。对照值为 A1 与 A2 中位数的算术平均；加速比为对照/B，延迟下降为 `1 - B/对照`。

| 输入 token | A1 ms | B 清理版 ms | A2 还原版 ms | 加速比 | 延迟下降 |
|---:|---:|---:|---:|---:|---:|
| 128 | 28.841 | 28.070 | 27.609 | 1.006× | 0.6%，无稳定收益 |
| 512 | 42.290 | 36.589 | 42.407 | 1.157× | 13.6% |
| 964 | 100.930 | 79.108 | 102.294 | 1.284× | 22.1% |
| 2001 | 327.852 | 236.317 | 332.084 | 1.396× | 28.4% |

512/964/2001 token 在三类内容中均观察到收益；2001 token 的逐内容加速比为 1.391～1.404×。128 token 的英文、中文 case 分别约 0.979×、0.970×，代码约 1.054×，不能宣传短请求稳定加速。A2/A1 的总体中位数漂移在预设 10% 范围内；这不是统计显著性证明。

本轮结果属于清理版。首次带日志实验版的单算子 1.55～1.73×、2001 token HTTP 延迟下降 28.3% 保留在[首次报告](t4_attention_e2e_aba_20261030_summary.md)，不能把它们标成清理版新测的单算子结果。

## 正确性与真实路径

- 8 组 GPU 数值/启动策略检查全部通过：5 组范围内 Prefill 使用 2 warps，短 Prefill、2D Decode、多序列 3 组回退路径使用原来的 4 warps。与 FP32 参考比较的最大 scaled error 约 0.1322，小于阈值 1。
- CPU scope guard 29 个用例通过，保护条件 AST 与首轮版本一致。
- A1/B/A2 的服务 GPU trace 各包含 24 次 Attention 调用，线程数分别为 128/64/128。清理版没有依赖实验命中日志证明路径。
- 重新核对计时、预热、profiling 与 Decode smoke 的生成 token ID，均一致；选中 token 的 logprob 最大绝对差为 0，阈值仍为 0.01。这不等于全词表 logits 检查。
- 三阶段服务日志各有 74 次成功 completion；按访问日志顺序识别的计时段没有 JIT warning 或 ERROR。
- 驱动报告 `source_restored=True`，自己的服务进程均已停止，云盘备份和本地归档清单校验通过。

## 机制证据及其边界

```mermaid
flowchart LR
    A[每 CTA 从 4 warps 调为 2] --> B[实际线程数 128 → 64]
    B --> C[静态每 SM 可驻留 CTA 2 → 4]
    C -. 与性能变化相符，尚非硬件计数器因果证明 .-> D[长 Prefill HTTP 延迟下降]
```

| trace 资源字段 | A1 / A2 | B |
|---|---:|---:|
| threads/block | 128 | 64 |
| registers/thread | 200 | 233 |
| allocated registers/block | 25600 | 15360 |
| shared memory/block，bytes | 12288 | 12288 |
| 静态 active blocks/SM | 2 | 4 |
| 估计 warp occupancy | 25% | 25% |

大白话：每组线程变少，单个线程用的寄存器反而增加，但整组的寄存器分配减少，所以静态资源模型允许同时放下更多组。两边的估计驻留 warp 数仍为 8，不能说“warp occupancy 翻倍”。这些是 trace 的编译资源和静态估算字段，尚无 Nsight 硬件计数器证明实际驻留 CTA、访存或 stall 的变化。

条件保护仍限定 SM75、FP16、14 Q heads / 2 KV heads / head size 64、单序列普通因果 Prefill、query 长度 128～2001、page size 16/32 等。未验证其他 GPU、BF16、量化、并发吞吐或流式 TTFT。128 token 是否缩小支持范围，应在最终拟提交版本中另行处理并验证；本轮未修改已测源码。

## 原始证据与复核

[归档 ZIP](artifacts/attention_clean_20261101/evidence.zip) 为 265818 bytes，SHA256：

`7b1786c325e68974cf5a0fc63802284b547a37ce538f0260ec15e7c9af593f5b`

[审计 JSON](artifacts/attention_clean_20261101/audit.json) 记录哈希、日志、正确性和全部统计；[逐请求 CSV](artifacts/attention_clean_20261101/http_latency.csv) 包含 144 条原始计时。归档中的 23 个文件和 22 个内部清单项均通过核验，5 个本地驱动/策略文件与实际执行版本逐字节一致。归档 Python 只作为数据读取，审计不执行它们。

在 WSL 内完整运行，无需 GPU：

```bash
cd /mnt/d/study/yan/xiangmu/aibushu/experiments/vllm_cuda_internship
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/analyze_attention_clean_evidence.py \
  --archive results/artifacts/attention_clean_20261101/evidence.zip \
  --output-dir results/artifacts/attention_clean_20261101
```

云盘原目录为 `vllm_project_backup/attention_clean_repeat_20261101_091121_170669_utc`，导出 ZIP 在其 `exports/` 同级目录下。Notebook 在实验成功后残留了一段重复上传等待，已中断该等待；`KeyboardInterrupt` 属于外围交付单元格，发生在实验 PASS、源码还原和备份完成之后。随后只读导出单元格再次核验同一个 ZIP，未重新跑实验。

下一步进入贡献评审准备：先对照目标上游分支讨论适用范围及配置策略，再决定是否产生新的拟提交版本。当前没有发布 PR，也不把这个固定模型配置的补丁视为通用最优策略。
