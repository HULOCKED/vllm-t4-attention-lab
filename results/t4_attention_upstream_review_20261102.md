# T4 Attention 上游适配评审：2026-11-02

2026-11-03 最新接续：[固定上游官方 wheel 的算子与服务验证](t4_attention_upstream_e2e_20261103_summary.md)已通过：独立官方 commit wheel 配合 torch 2.14 / Triton 3.8，56 个算子版本检查、392 个 GPU 样本与 144 条 HTTP A/B/A 样本通过。512/964/2001 token 的 HTTP 延迟下降 14.4%/22.7%/28.7%。这已补上指定上游版本的实测基线和服务集成证据；官方完整测试矩阵、从源码构建及 3D/split-K 仍未覆盖。下文保留静态评审当时的状态，其“主线尚未实测”不代表最新状态。

当前结论：已验证的清理版适合作为项目成果和上游性能讨论的证据，但还没有达到直接提交主线性能 PR 的条件。主要缺口是触发范围与已测范围不完全一致，以及主线基线尚未实测。此次没有修改已验证策略、上传包或 GPU 环境。

2026-11-03 补充：已完成[28 组边界与 KV 前缀验证](t4_attention_boundaries_20261103_summary.md)，包含 11 个正式命中的非零前缀合成输入；数值与启动策略均通过。下文“前缀缺口”描述保留评审当时的证据状态，现已获得这些具体输入的补充证据，仍非任意长度或真实 chunked-prefill 服务验证。主线 GPU 复测仍未进行。

## 固定上游快照

本次读取官方 `main` 后固定到 commit `be09292f0904ae594c5eeca401a926baefb90be5`，后续结论只针对这一快照。

- [Attention 源码](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/v1/attention/ops/triton_unified_attention.py)
- [已有算子测试](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/tests/kernels/attention/test_triton_unified_attention.py)
- [贡献指南](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/docs/contributing/README.md)
- [PR 模板](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/.github/PULL_REQUEST_TEMPLATE.md)

官方文件副本、下载地址和 SHA256 在 `artifacts/upstream_review_20261102/sources.json`。根目录 `CONTRIBUTING.md` 返回 404，实际依据为 `docs/contributing/README.md`，不把缺失文件当作缺少贡献规则。

## 离线兼容性结果

| 检查 | 结果 | 能说明什么 |
|---|---|---|
| 上游文件与实测 wheel 文件相同 | 否 | 不能沿用 wheel 哈希保护直接安装到主线 |
| 清理版 `git apply --check` | 通过，偏移 13 行 | 补丁上下文仍可匹配 |
| 应用后 Python AST 解析 | 通过 | 语法有效 |
| 反向应用后逐字节还原 | 通过 | 临时树内可精确撤销 |
| 当前主线上 GPU 正确性/性能 | 未运行 | 不声称兼容性或收益已验证 |

文件内 AST 比较显示 `kernel_unified_attention` 未变化，`reduce_segments` 与 `unified_attention` 已变化；其他依赖文件未做完整传递依赖比较。主要差异是 split-K 路由、scratch 行数保护和空 segment 归约处理。对 q≥128 的候选路径，当前路由仍因 query 长度大于 8 选择 2D，但这只是静态源码判断，不能替代实际运行。

结果保存在[兼容性 JSON](artifacts/upstream_review_20261102/compatibility.json) 和[源码差异](artifacts/upstream_review_20261102/upstream_delta.diff)。检查仅在临时目录运行，不导入归档代码，不调用 CUDA，不修改已安装的 vLLM。

## 需要先收敛的范围

| 问题 | 已有证据 | 处理方向 |
|---|---|---|
| 128 token 仍触发候选 | 清理版英文/中文 case 约 0.979×/0.970×，总体约 1.006× | 不宣传短请求收益；下一版本应依据边界扫描决定下限，不能把 512 当成已证明的最优分界 |
| guard 只限制 query 长度，不限制 KV 前缀 | q≥128 且已有 KV 前缀的请求也可能命中；本轮 5 个命中探针都是 prefix=0 | 补覆盖，或在新的拟提交版本中明确收窄；不能为了做 CPU 判断把 GPU 序列长度 `.item()` 同步到主机 |
| 非零前缀证据有限 | 扩展单算子曾强制 2 warps 测 q127/prefix65；它未覆盖正式 guard 的 q≥128 前缀区间 | 这是覆盖缺口，不是已发现数值错误；前缀缓存关闭也不等于所有 chunked prefill 都无历史 KV |
| 硬编码模型头配置与长度 | 实测仅覆盖 14 Q / 2 KV / head size 64 的特定策略 | 保留窄范围，先讨论是否值得进入通用实现，暂不扩大到其他 head/比例 |
| 每次匹配调用检查设备能力 | 当前使用 `torch.cuda.get_device_capability(q.device)` | 评估上游平台接口、设备缓存和多 GPU 语义；暂未量化这项 CPU 开销，不能凭感觉更换 |
| 上游默认测试未覆盖触发组合 | 读取的主矩阵为 BF16、head size 128/256、头配置 (4,4)/(8,2)/(5,1) | 需要显式的 T4 FP16、14/2/64 回归与实际 launch 验证；只跑默认矩阵不能证明新分支 |

CPU guard 的模拟测试证明分支选择符合给定条件，不证明未运行 shape 的 GPU 正确性。现有 29 个 guard 用例、8 个 GPU 探针和 23 个早期合成 fixture 的作用应分开陈述。

## 技术核心与面试讲法

```mermaid
flowchart LR
    A[长 Prefill 的 Attention 是主要热点] --> B[保持算术和 tiling 不变]
    B --> C[4 warps 改为 2 warps]
    C --> D[每 CTA 分配寄存器减少]
    D --> E[静态可驻留 CTA 从 2 到 4]
    E -. 机制假设，尚无硬件计数器验证 .-> F[2001 token HTTP 延迟下降 28.4%]
```

这是一项 **launch policy 优化**，即选择一个 kernel 用多少线程协作，不是重写 Attention 算法。每 CTA 从 128 线程变成 64 线程，静态每 SM 可驻留 CTA 从 2 到 4，但两边估计驻留 warp 数均为 8，所以不能说 warp occupancy 翻倍。

项目的技术含量在完整证据链：热点定位 → 可验证的假设 → 数值参考 → 单算子筛选 → 真实服务路径 → A/B/A → 回退范围与负结果。RMSNorm 和简单 lm_head 没有胜过成熟基线、128 token 没有稳定收益，同样是工程判断的证据。

## 当前可对外使用的结论

可以表述：在固定 vLLM 0.32.0 wheel、T4、FP16、Qwen2.5-0.5B 的串行单输出 token 请求中，清理版候选对 512/964/2001 输入 token 的 HTTP 中位延迟分别下降 13.6%/22.1%/28.4%。归档的 144 条计时可离线重新计算，实际服务线程数经 trace 确认，测试后源码已还原。

不能表述：所有 T4 模型通用加速、当前 main 已复现、吞吐提高 39.6%、流式 TTFT 下降 28.4%、硬件 occupancy 翻倍、全词表 logits 完全一致、已有上游合并贡献。

## 下一阶段

已准备[本地英文性能讨论草稿](../contributions/t4_attention_performance_discussion_draft.md)，用于审阅和解释问题；没有发送到 GitHub。先确定维护者是否接受窄范围 launch policy，再针对固定上游 commit 准备新候选。若继续做 GPU 验证，应优先覆盖 query 下限与非零 KV 前缀，而不是重跑已归档的全部探索。

真正提交前按官方指南处理人工逐行审阅、AI 辅助披露、提交归属和 DCO sign-off；不自动填写用户署名或替用户确认 DCO。官方 PR 模板还要求 agent 使用项目 `/pr-checklist`，本次未创建 PR，也未将本地草稿标记为通过该检查。

离线复核完整命令：

```bash
cd /mnt/d/study/yan/xiangmu/aibushu/experiments/vllm_cuda_internship
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/review_attention_upstream.py
```
