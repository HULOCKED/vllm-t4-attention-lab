# 固定上游官方 wheel 的服务验证

本轮使用 commit `be09292f0904ae594c5eeca401a926baefb90be5` 的官方预编译 wheel，创建独立 Python 环境，运行完整 vLLM 服务。与此前“上游单文件 + 0.32.0 wheel 依赖”的实验分开保存。实验结果以导出包和离线审计为准。

## 完整单元格

在 Colab T4 运行时中，把 [install_upstream_wheel_colab.py](install_upstream_wheel_colab.py) 的**完整内容**放入一个新代码单元格运行。它从官方 commit 索引选择 x86_64 wheel，用 `uv` 创建 `/content/vllm_upstream_be09292/.venv`，检查依赖、源码 SHA、CUDA 运算与 custom op 注册。安装报告可直接下载，不需要云盘授权。

出现 `EXACT_UPSTREAM_ENV_READY` 后，把 [run_attention_upstream_e2e_colab.py](run_attention_upstream_e2e_colab.py) 的**完整内容**放到另一个新代码单元格运行。不要点“全部运行”。运行前需要空闲的 8000 端口，脚本不会停止不属于它的服务。

固定候选与上游单文件测试的源码 SHA 相同。8 组数值和实际 launch 检查通过后，依次启动原版 A1、候选 B、还原原版 A2。每个阶段包含 24 次预热、16-token decode smoke、1 次短 profile 和 48 个不启用 profiler 的正式请求。正式输入包含英、中文和代码三种内容，长度为 128/512/964/2001 token，每个组合重复 4 次，顺序固定且逐阶段一致。

服务的 GPU trace 应证实每阶段 24 次 Attention 调用分别使用 128/64/128 threads。输出 token ID 和选中 token 的 logprob 对齐；不等于全词表 logits 或完整生成质量验证。HTTP 指标是并发 1、生成 1 个 token 的完整非流式往返耗时，不是流式 TTFT 或吞吐。

随后在同一环境，将 [run_attention_upstream_kernel_colab.py](run_attention_upstream_kernel_colab.py) 的完整内容放到一个新代码单元格运行，可完成 28 输入、56 版本数值与实际 launch 检查，以及 392 个随机交错 CUDA Graph 计时。这个单元格不修改安装源码，使用与服务完全相同的原版和候选 SHA。下载 `Download verified upstream_kernel ZIP`；不能把旧 Triton 版本的算子计时当作本轮新编译器的结果。

## 保存与复核

本轮没有依赖云盘挂载。导出文件在 `/content/attention_upstream_e2e_backup/exports/`，属于临时运行时；`backup PASS` 只代表该运行时内的复制和哈希核验。完成后立即通过 `Download verified upstream_e2e ZIP` 下载并核对显示的 SHA256，同时保留独立安装报告。在结果落盘前不要删除运行时。

离线审计器 [analyze_attention_upstream_e2e_evidence.py](../scripts/analyze_attention_upstream_e2e_evidence.py) 检查两个证据包的身份、文件清单、实际执行脚本、依赖和官方 wheel 来源，并从原始记录重算 HTTP 统计和输出误差。审计器不执行 ZIP 内的 Python。

异常退出时也会尝试停止本轮服务、还原源码、导出失败报告。若脚本被强制中断且未确认还原，不要继续其他实验；先检查原版 SHA256：`c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da`。

本实验仍限定 T4、FP16、14 Q heads / 2 KV heads / head size 64、受保护的单序列 2D Attention 路径。它不是从源码构建，也不覆盖官方完整测试集、其他 GPU、量化、多并发或 split-K/3D 路径。
