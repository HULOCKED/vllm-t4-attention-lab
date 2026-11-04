# GPU 额度停止点：2026-11-03

用户要求持续自主推进，仅在 GPU 额度耗尽或确实需要用户参与时停下。**本轮在 Colab 明确显示“无法连接到 GPU 后端，因为已达到使用量限额”时停止 GPU 操作。** 不把一次成功实验当成必须等用户说“继续”的节点。

## 已持久保存

- 固定上游官方 wheel 的 56 个算子版本检查、392 个 GPU 时间、144 条 HTTP A/B/A，均已下载并离线审计。主报告：`results/t4_attention_upstream_e2e_20261103_summary.md`。
- 实际原版/候选 Attention PTX、SM75 dot 与 SM80 仅编译控制均已成功验证、下载并离线重新统计。报告：`results/t4_attention_codegen_20261103_summary.md`。成功包 SHA256：`f64aa69b893fb1b34bd002b880d0dc49ae3535355b68d24f835e12ea2f50b164`。
- 首次代码检查的记录属性异常保留在 `results/artifacts/attention_codegen_20261103/attempt1_failed.zip`。
- CUDA FlashInfer 首次 JIT 的完整诊断保留在 `results/artifacts/attention_flashinfer_probe_20261103/attempt1_toolchain_mismatch.zip`，SHA256 `e7aefe98107a7644b83aa5be60325ca4b6fa652b387e11588d293395717063df`。

没有本轮云盘持久副本；以上本地证据已经落盘。没有发送上游评论、issue、PR 或 DCO 签署。

## 新认识及尚未完成的工作

Triton 3.8 在实际 SM75 Attention 中生成 FP32 FMA，没有 MMA。2 warps 是现有路径的局部优化，不能当成 Tensor Core 恢复。相关 vLLM issue #60821、提示 PR #61015 与 FlashInfer 恢复 PR #55380 已存在；不能另开重复的警告/恢复 PR。公开原始检索与源码 JSON 在 `results/artifacts/upstream_regression_20261103/`。

同输入 FlashInfer `fa2` CUDA 对照尚无数值或性能结果。首次失败的根因为当前 wheel 依赖中 nvcc 13.4.92 配合 CUDA runtime 13.0 头文件，CCCL 拒绝编译。没有修改数学公式、放宽误差或绕过兼容性检查。已准备匹配 CUDA 13.0 的独立 SDK，保留 vLLM 环境原依赖。

## 笔记本实际位置

- 127：精确上游环境安装成功（旧输出，恢复时不能据此判断新环境存在）。
- 128：上游官方 wheel 服务 A/B/A PASS，已取回。
- 129：同一 wheel 单算子 PASS，已取回。
- 130：首次 PTX 检查记录阶段失败，已取回诊断。
- 131：修正后的 PTX 检查 PASS，已取回。
- 132：CUDA FlashInfer 对照在 JIT 编译期失败，已取回诊断。
- 133：新建但仍为空。尝试填入 SDK 单元格时运行时断开，随后重连明确显示 GPU 额度上限。**SDK 安装单元格尚未运行。**

不要点“全部运行”，不要重跑已经冻结完成的实验来填时间，不要将保留输出当成当前进程或环境状态。用户仅允许内置浏览器网页 DOM 操作，不控制桌面鼠标键盘。

## 恢复后顺序

1. 确认 GPU 是否可连接；仍显示额度上限就停止，不切换账号或购买资源。
2. 用新的完整检查单元格确认 `/content/vllm_upstream_be09292/.venv/bin/python` 是否存在及实际版本。若是新运行时，先运行 `cloud/install_upstream_wheel_colab.py` 的完整内容，安装固定官方 commit wheel；无需再尝试此前失败的云盘授权。
3. 新空白单元格运行 `cloud/install_cuda130_toolchain_colab.py` 的完整内容。它只安装到 `/content/cuda_toolchain_130`，固定 nvcc/CRT/NVVM 13.0.88、runtime 13.0.96、CCCL 13.0.85，并编译 SM75 cubin 检查编译器和头文件一致性。必须出现 `CUDA130_TOOLCHAIN_READY`。
4. 新空白单元格运行 `cloud/run_attention_flashinfer_probe_colab.py` 的完整内容。当前 bundle SHA256 为 `b2fad9c02b38b1b23568c87ab038a82ffd6a9b33d813f9be181b22fe46898327`。它先选择独立 SDK，再比较原版、2-warps、FlashInfer `fa2`，只探测 q128/q964，规划和 JIT 不进入计时。不修改服务后端或安装源码。
5. 编译/运行有问题时保存诊断并按实际根因修复。成功时立即下载 `Download verified flashinfer_probe ZIP` 到本地、核验清单并审计。只有得到结果后才决定是否扩展输入或做服务后端比较。

先前计划的官方 pytest 回归扩展尚未编写或运行；已获取固定上游 `tests/AGENTS.md`、lint 配置与官方测试文件。因为发现更深的编译器路径问题，当前优先补成熟 CUDA 基线，再决定窄模型 launch policy 是否值得推进贡献。不能把“准备了规范/脚本”描述为“官方测试已经通过”。
