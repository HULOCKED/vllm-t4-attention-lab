# T4 静态基线 token 分歧复测

[原始 A/B/A](t4_kv_prefill_policy_20261116.md) 两次静态 512 的同一条短流在第 2 个输出选出 ID 220 或 279。复测从 seed 20261121 逐 token 重建原始三条 128 输入 / 64 输出 token prompt，第三条为目标。只用固定 wheel 的原版 Scheduler、静态 512、FP16、greedy，在没有长 Prefill 注入时比较三种到达模式。 [复现命令](../docs/serving_stage1.md#静态基线第-2-个-token-的复测)

| 目标请求到达模式 | 普通重放 token 220 / 279 | top-5 重放 token 220 / 279 | top-5 返回的第 2 步 logprob 差（220 − 279） |
|---|---:|---:|---:|
| 单请求 | 12 / 0 | 12 / 0 | 0.0078125 |
| 三条同时发送 | 11 / 1 | 12 / 0 | 0 |
| 两条同伴提前 15 ms | 12 / 0 | 12 / 0 | 0 |

三种模式各有普通重放 12 次和带分数重放 12 次，共 72 次。所有目标请求的第 1 个 token 都为 315。每个评分条件的 12 次返回中，两候选均在 top-5 内且组内分差一致。普通的三并发重放中复现了 `315 → 279`，同一目标 prompt 在没有长 Prefill 的原版 Scheduler 上也可产生两种结果。

将 72 条目标序列与两次原始静态基线逐 token 比较。**71 条与 A1 的整段 64 token 一致，1 条与 A2 的整段 64 token 一致。** A2 分支的复现请求是 `drift-4-c3-False-2`，记录在本轮 ZIP 的 `replays.json`。对照来自原始 A/B/A ZIP 的 `A1/trial-5.json` 和 `A2/trial-5.json` 中第 3 条短流。

另采的三份 GPU trace 都开启 logprobs，且均输出 `315 → 220`。单请求采样的早期执行包含一条 Prefill 和随后的单路 Decode。两个并发采样都观察到两条 128-token Prefill 和一条 Decode 同步执行，以及三路 Decode。这样可以定位组批形状存在差异。唯一的 279 来自未采分数与 trace 的普通重放。要确定它的具体数值来源，需要捕获同一次分歧的请求级 Scheduler 步与采样前 logits。这轮支持把组批依赖和近并列候选纳入正确性评估。

[原始证据 ZIP](artifacts/serving_decode_drift_20261116/evidence.zip) 为 3,635,791 字节，SHA256 `654f6203bb0f2d67a9d905fa48e5e33fab76937e12743886d9a0f0e5595f4c2e`，与 Colab 一致。[本地审计](artifacts/serving_decode_drift_20261116/audit.json) 验证了 21 个文件、72 次复放和三份 GPU trace，结果为 `PASS`。
