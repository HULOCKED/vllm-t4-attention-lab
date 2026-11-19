# V2 n-gram 草稿准入的候选优化

## 两处输出分歧

从 [T4 原始 A/B/A](t4_decode_lookup_20261119.md) 中取出两次分歧前的相同前缀，按固定 V2 kernel 的规则重建草稿。SSE 只给出已交付 token，没有直接记录草稿缓冲区或采样前 logits。下表中的草稿来自重建。

| 普通负载索引 | 首次分歧 | 重建的草稿 | SSE 的输出与推断 |
|---:|---:|---|---|
| 1、9 | 第 18 个 token | `[101945, 101945]`，历史未命中 | 仅返回 105053，原版返回 14777。首个草稿应已被拒绝，差异位于目标输出。 |
| 7、15 | 第 10 个 token | `[553, 3019]`，历史命中 | 两个草稿与两边输出的第 8、9 个 token 相同。第 10 个为目标模型额外输出，原版 382，投机版 1447。 |

这支持先查单行 Decode 和多行验证的目标 logits 或选择行为。第二例确实有命中，只跳过空匹配不能覆盖该分歧。用同一组可见因果前缀，在本地 3050 Ti、Transformers FP16/SDPA 中对照一行与三行前向。第二例的两个候选在单行模式中都为 `25.1875`，三行模式变为 `25.171875 / 25.1875`，赢家同样从 382 变成 1447。第一例也观察到接近同分和翻转，但翻转方向与 T4 相反。结果验证了 shape 变化可翻转近并列候选的机制，T4 上各次分歧的具体 logits 仍待采集。下一次服务实验会给这两个 prompt 额外采集带候选分数的响应，独立于性能段。 [本地 shape 对照原始数据](artifacts/decode_lookup_gate_20261119/forced_logits_local.json)

## 改动位置与测量边界

V2 异步 Scheduler 会在 GPU 产出下一批草稿之前，按配置先为每条请求放入两个 `-1` 占位符。普通文本路径不回传 GPU 草稿内容给 Scheduler。仅让 GPU drafter 写无效 ID 仍可能触发三行目标模型前向。强制读回匹配标记会引入 CPU/GPU 依赖。

候选在 `AsyncScheduler._update_after_schedule` 决定**下一步**的草稿占位符。它增量维护已提交历史的 token 对，最近四个相邻 token 对出现历史重复时保留草稿。信号可能落后于 GPU 正在处理的输出，因此属于调度预测。当前步的输出占位计数和拒绝回滚使用原来的逻辑，结构化输出、非 greedy、可续接及带 encoder 请求走原逻辑。补丁限定到内置 V2 `ngram`、单卡、至多两个草稿配置。实验通过独立 Python overlay 启动 B。

从 T4 原版输出进行真实序列重放。下面示例模拟 Scheduler 看到的已提交前缀比 GPU 草稿前缀落后一个 Decode 步。未来一行或三行均按逻辑验证数量计入，尚未换算服务耗时。

| 负载 | 原版 n-gram 前向步 / 投影行 | 候选前向步 / 投影行 |
|---|---:|---:|
| 常规短提示 | 922 / 2766 | 948 / 1696 |
| 历史随机 token | 671 / 2013 | 712 / 1716 |
| 重复对照 | 106 / 318 | 108 / 304 |

常规提示减少 **38.7%** 验证行，但前向步数增加 **2.8%**。先前 trace 中三行步的耗时接近单行步，所以必须测实际 TPOT、吞吐及 Graph 回放，不能从行数得出延迟收益。A/B/A 三组使用相同的动态草稿捕获配置，单请求使用 2 个草稿，并让 Graph 管理器捕获 1 和 3 两种 Decode 宽度。两段诊断 trace 分别覆盖常规提示和重复提示。

本地已完成对固定源码的静态验证、异步占位符行为模拟和 768 组增量历史对照。服务正确性及端到端收益仍待验证。

```bash
python benchmarks/analyze_decode_lookup.py \
  --archive results/artifacts/serving_decode_lookup_20261119/evidence.zip \
  --member A1/general.json --committed-history-lag 1 --output dist/lookup_gate_replay_general.json
python cloud/make_serving_stage1_colab.py --compare-lookup-gate \
  --output dist/serving_decode_lookup_gate_colab.py
```
