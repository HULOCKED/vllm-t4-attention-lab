# Attention 边界与 KV 前缀验证

2026-11-03 更新：用户完成授权后成功挂载云盘，28 组 GPU 测试全部 PASS，安装源码保持不变；本地归档审计通过，588 条计时已保存。当前无需重跑。详见[结果报告](../results/t4_attention_boundaries_20261103_summary.md)。下文 2026-11-02 为历史接续记录。

2026-11-02 接续状态：T4 已连接，实时核验固定软件版本和原版源码哈希通过；Drive 挂载返回 `ValueError: mount failed`，正在等待用户手动完成网页授权。本轮 GPU 用例尚未运行，不能记为 PASS 或数值失败，也未遇到 GPU 配额上限。

Notebook 121 是完整测试单元格；首次运行在环境/云盘前置检查处停止。122 是带实时日志的 `LIVE_RESTORE_20261102` 环境恢复/挂载单元格。旧 117/118 保留的输出不能作为新运行时恢复成功的证据。刷新后先完成 122 的挂载，看到 `LIVE_ENV_AND_DRIVE_READY_20261102` 再运行 121。不要点全部运行。

新增文件：

- `benchmarks/bench_attention_boundaries.py`：28 个固定 fixture；原版、已验证清理版、强制 2 warps 诊断版；不修改安装源码。
- `scripts/prepare_attention_boundary_bundle.py`：只做 CPU 语法、用例清单与 ZIP 往返检查。
- `cloud/attention_boundary_bundle.zip`：10562 bytes，SHA256 `4f3dc7a1aa098a58af3fcfb00f80a0e89c2e709b50a82a931599925ae8eaa2c6`。
- `cloud/run_attention_boundaries_colab.py`：已填入 Notebook 的完整单元格，包括同一 ZIP 的 base64、哈希检查、执行及导出链接。
- `cloud/restore_boundary_environment_colab.py`：实时输出的完整环境恢复单元格。

CPU 检查通过：5 个 Python 文件语法、28 个唯一 fixture、非负前缀与正 query 长度、ZIP 往返。该检查没有导入 GPU 模块，也没有证明 GPU 正确性。

输入包括 q=1/64/127/128/129/192/256/384/511/512/513/768/964/1024/2001/2002 的无前缀点，q≥128 的多个非零前缀（含 prefix=2048），page32，以及多序列回退。它们是合成算子输入，不受当前服务 max-model-len=2048 限制，也不代表该服务支持超长请求。

每个 fixture 逐一建立 FP32 dense reference，三次正确性检查、实际 launch metadata 检查后，执行交错顺序的 CUDA Graph 计时。强制版在 guard 范围外的结果仅供诊断，不自动扩大清理版适用范围。指标是单算子 GPU 时间，不用于选择已经验证的 HTTP crossover。

每完成一组向独立备份目录写 checkpoint；最终保存源码快照、脚本、原始计时、清单及 ZIP。结果若只存在 `/content` 则不是持久备份，必须下载后才能关闭运行时。当前 Notebook 版本仍要求云盘备份成功后才开始计算。

本轮没有修改已有清理版策略、补丁或旧上传包。下一步是完成云盘授权，运行 121，校验导出包并审计结果；在此之前不启动主线适配或新的服务 A/B/A。
