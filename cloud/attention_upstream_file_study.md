# 固定上游 Attention 文件验证

2026-11-03 已完成：28 组输入、56 个版本检查、392 个计时样本通过，本地 ZIP 和离线审计已完成。详见[结果报告](../results/t4_attention_upstream_file_20261103_summary.md)。本轮改用新单元格 126 的运行时备份模式，并立即下载到本地；125 为未运行的云盘版本，不要重复运行。云盘没有新增本轮持久副本。

目标 commit：`be09292f0904ae594c5eeca401a926baefb90be5`，冻结官方源码见 `results/artifacts/upstream_review_20261102/`。

本阶段仅在固定 wheel 依赖环境中导入该 commit 的独立 Attention 文件和精确补丁版，验证两者在相同 FP16 fixture 上的数值、launch 和 CUDA Graph 计时。**不是完整主线安装、官方全套测试或主线端到端性能验证。** 不替换已安装源码，不覆盖旧报告。28 个 fixture 来自已经冻结的边界/前缀用例，比较上游 baseline/clean 两个版本，预期 56 个版本检查、392 个计时样本。

本地准备完整命令（WSL）：

```bash
cd /mnt/d/study/yan/xiangmu/aibushu/experiments/vllm_cuda_internship
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/prepare_attention_upstream_bundle.py
```

CPU 检查已通过：8 个文件语法、上游原文件哈希、补丁应用与反向精确还原、补丁后文件哈希、ZIP 往返。执行文件 `benchmarks/bench_attention_upstream_file.py`；复用被冻结的数值参考和 CUDA Graph 计时 harness，保存依赖版本清单、执行源码及逐组 checkpoint。

上传包 `cloud/attention_upstream_file_bundle.zip`：38131 bytes，SHA256 `fc74b4f9d80c7f21866a954249b2c22486e79f92abd1e5671f775ae6a6e5c1f4`。

完整 Colab 单元格为 `cloud/run_attention_upstream_file_colab.py`。其中嵌入同一上传包，检查整个 ZIP、内部清单与语法后才运行，最终验证云盘导出包并显示下载链接。

2026-11-03 接续：此前 runtime 已释放。实时诊断单元格 123 确认 T4 可用、ENV_EXISTS=False、DRIVE_READY=False。新单元格 124 使用 `LIVE_UPSTREAM_RESTORE_20261103` 标记，正在恢复固定环境；不要把旧 122 的 READY 当作当前状态。GPU 测试尚未开始，没有配额上限提示。
