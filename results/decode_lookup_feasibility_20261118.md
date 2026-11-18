# 单路 Decode 的 n-gram 投机验证可行性

[上一轮对照](local_3050ti_lm_head_traffic_20261118.md)发现，本地单行 LM head 的时间接近读取完整权重的时间。无损压缩原型由于解包开销未能提速。本轮检查另一个办法，即让多个待验证位置在同一次目标模型前向中共享一次投影。

```text
普通 Decode   已有历史 → 目标模型前向 → 生成一个 token → 再调用模型
n-gram 路径   已有历史 → 从历史找相同词尾 → 提议多个 token
                                → 目标模型一批校验 → 只接受连续正确的前缀
```

## 离线重放

固定 wheel 默认 GPU Model Runner V2 的 `ngram` 路径在历史中查找与当前词尾相同的最长 2–5 token 片段，长度相同时取最近匹配。它提议该片段之后的 2 或 4 个 token，缺失的槽位用最后一个输出 token 填满。CPU proposer 取最早匹配且不填满，作为补充对照保存在 JSON。Python 重放器与两个正式 V2 Triton kernel 在 3050 Ti 上对照了每档 1,142 个序列，草稿逐项相同。CPU 版另与上游函数核对 4,096 个短序列。 [V2 n-gram 实现](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py) · [CPU n-gram 实现](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/v1/spec_decode/ngram_proposer.py#L206)

离线用原始 greedy token ID 代替目标模型在线验证。首 token 来自 Prefill，随后按连续匹配草稿数加一个目标 token 推进，直到输出上限。投影行数计入提前验证但最终被丢弃的行，忽略运行时额外的 padding 或末步裁剪。

| 输入来源 | 请求数 | 串行 Decode 步数 | 草稿 2 时的目标调用 | 草稿 4 时的目标调用 | 串行 / 草稿 2 / 草稿 4 的投影行数 |
|---|---:|---:|---:|---:|---:|
| 此前 T4 流式测试，随机 token prompt | 24 | 1512 | 671（少 55.6%） | 527（少 65.1%） | 1512 / 2013 / 2635 |
| 本地 Qwen，问答、代码与翻译等短提示 | 8 | 504 | 475（少 5.8%） | 472（少 6.3%） | 504 / 1425 / 2360 |
| 本地 Qwen，刻意构造的重复文本对照 | 2 | 126 | 60（少 52.4%） | 46（少 63.5%） | 126 / 180 / 230 |

T4 记录来自原始 A1 归档。其 prompt 采用随机 token，模型输出仍可能形成循环，所以该组接受率不可外推为常规文本业务。常规短提示和重复对照由同一固定 Qwen checkpoint、FP16 和 Transformers 4.51.3 在本机生成。每条均为 64 输出 token。报告的调用次数是假设目标模型产出与基线一致的离线重放，真实 speculative 路径的数值一致性要与服务 A1 实测对照。 [T4 重放](artifacts/decode_lookup_20261118/t4_replay.json) · [本地重放](artifacts/decode_lookup_20261118/local_replay.json) · [冻结 token IDs](artifacts/decode_lookup_20261118/lookup_workload.json)

普通短提示在原版 V2 k=2 的 475 个重放步中有 456 步完全没接受草稿。模拟只在没有匹配任何 n-gram 时走单 token 路径，普通短提示仍执行 475 次模型调用，投影行数由 **1425 降到 555**。重复对照仍是 60 次调用，投影行数由 180 降到 132。历史 T4 负载存在取舍，调用数从 671 增到 699，投影行数由 2013 降到 1603。填充草稿偶尔能被目标模型接受。行数和调用数无法直接换算为延迟，这个方案尚未修改 Scheduler，实测需确认省下的计算能否覆盖可变验证形状的 CUDA Graph 成本。

## 本地投影验证

RTX 3050 Ti Laptop 4 GiB，WSL，PyTorch 2.7.1+cu118。使用真实 Qwen FP16 LM head 权重和不同的合成激活行，在 CUDA Graph 内对比多次单行 `torch.mm` 与一次多行 `torch.mm`。单算子计时采用两条路径交错、5 轮中位数，双方预分配输出。

| 投影行数 | 逐行调用（ms） | 一次多行调用（ms） | greedy token 一致 |
|---:|---:|---:|---:|
| 1 | 1.454 | 1.454 | 16/16 |
| 2 | 2.907 | 1.468 | 32/32 |
| 3 | 4.361 | 1.472 | 48/48 |
| 4 | 5.815 | 1.476 | 64/64 |
| 5 | 7.269 | 1.480 | 80/80 |

真实权重下，一次处理三行的投影耗时接近处理一行。这组微基准表明验证批处理有机会摊薄投影成本。目标模型的 Attention、MLP、KV Cache、采样校验和服务调度仍要在 T4 端到端实测。 [原始 CUDA 计时](artifacts/decode_lookup_20261118/lm_head_rows.json)

## T4 服务验证入口

首轮选择草稿上限 2。在 8 条普通提示的 V2 重放中，草稿 4 只额外省了 3 次目标调用，需多验证 935 行。现有运行器已接入 A1 默认 Decode → B 内置 `ngram` → A2 默认 Decode，每组分别采 TTFT、TPOT、E2E、吞吐和 draft/accept 计数，对每条请求与 A1 比较 greedy token。三个负载分开统计。另在重复对照上独立采 trace，便于核对 CUDA Graph 行为。首轮端到端运行待 T4。

```bash
python cloud/make_serving_stage1_colab.py --compare-decode-lookup \
  --output dist/serving_decode_lookup_colab.py
```
