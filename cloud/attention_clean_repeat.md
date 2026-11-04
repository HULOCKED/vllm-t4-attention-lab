# 清理版 Attention 复测

当前适用环境：仍连接的 Colab Tesla T4，`/content/vllm-env`，vLLM 0.32.0 / PyTorch 2.13.0+cu130 / Triton 3.7.1。模型固定到 `7ae557604adf67be50417f59c2c2f167def9a775`，与第一次 A/B/A 一致。

## 当前接续点：2026-11-01

清理版已在恢复的 Colab T4 上完成 GPU 正确性与服务 A/B/A。8 组 preflight、144 条计时和 128/64/128 线程真实路径核验通过；源码还原为 True，自己启动的服务均已停止。无需重复运行这一轮。

- 首轮完整原始数据已导入并校验：`results/artifacts/attention_20261030/evidence.zip`。
- 清理版 CPU 检查已通过：`results/artifacts/attention_clean_candidate/cpu_checks.json`。
- 清理版上传包已保存在本地：`cloud/attention_clean_repeat_bundle.zip`。
- 完整 Colab 单元格已保存在本地：`cloud/run_attention_clean_repeat_colab.py`。
- 清理版本地证据：`results/artifacts/attention_clean_20261101/evidence.zip`，265818 bytes，SHA256 `7b1786c325e68974cf5a0fc63802284b547a37ce538f0260ec15e7c9af593f5b`。
- 清理版 2001 token HTTP 延迟下降 28.4%；128 token 无稳定收益。完整口径见[复测报告](../results/t4_attention_clean_repeat_20261101_summary.md)。

云盘归档在 `vllm_project_backup/exports/attention_clean_repeat_20261101_091121_170669_utc.zip`，本地 23 个文件哈希及统计已通过离线审计。Notebook 的实验成功后曾残留重复上传等待，已中断这一外围等待并通过只读单元格取回归档；不要为清除该 KeyboardInterrupt 重跑实验。

## 本地准备

在 WSL 中完整运行以下命令，可重建补丁、执行 CPU 检查并生成确定性上传包：

```bash
cd /mnt/d/study/yan/xiangmu/aibushu/experiments/vllm_cuda_internship
/home/yhoohyoo/venvs/vllm-cuda/bin/python scripts/prepare_attention_clean_repeat.py
```

上传包为 `cloud/attention_clean_repeat_bundle.zip`，包含清理版策略、GPU 探针、新版复测驱动及两个原有驱动的固定版本，不需要重新上传整个项目。包中的清单记录每个文件的 SHA256。

## 运行内容

1. 原版源文件 SHA256 必须与冻结版本一致，才允许临时安装清理版。
2. 独立子进程检查 5 组匹配路径确实采用 2 warps；短 Prefill、2D Decode、多序列共 3 组范围外路径保留 4 warps。8 组都与 FP32 参考比较。
3. 原版 A1、清理版 B、还原版 A2 各自启动新服务。保持前缀缓存关闭和相同请求顺序。
4. 三类输入 × 四种长度构成 12 个固定 token-ID case。每个 case 每阶段测 4 次，即每长度每阶段 12 条，总计 144 条。
5. 每阶段在计时前采集一份服务端 GPU trace，检查 24 层 Attention 的实际 block 线程数。每阶段的真实启动参数分别应为 128、64、128。保存的 occupancy 字段属于静态资源估算，不视为硬件计数器实测。
6. profiler 停止并完成第二轮预热后才计时。记录请求 UTC 起止时间，便于区分预热、profiling 和计时段的日志。
7. 核对生成 token、选中 token 的 logprob 和 16-token Decode smoke。原误差标准不自动放宽。
8. 终止自己启动的服务、还原源码，校验云盘备份，再导出本轮 ZIP。硬终止无法执行清理；下次运行仍要求匹配原版哈希。

所有新结果使用 `attention_clean_repeat_*` 命名，不覆盖首次实验。冻结报告中的 `independent_session=False` 保留原样，不声称受控的跨会话独立复现。本轮 GPU 测试已通过。

## Colab 解包后命令

Notebook 提供的上传单元格会验证 ZIP 哈希和内部清单，解包到新的 `/content` 子目录，再用 `/content/vllm-env/bin/python` 执行包内 `benchmarks/bench_attention_e2e_clean.py --output-root /content/gdrive/MyDrive/vllm_project_backup --rounds 4`。输出中的 `export_zip` 和 `export_zip_sha256` 用于下载完整证据；出错时也尽量保存失败报告与源码还原状态。
