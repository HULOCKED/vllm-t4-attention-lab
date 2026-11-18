# 单路 Decode 的 LM head 归因与受保护 INT8 筛选

## T4 原始证据

对 [vLLM 采样 A/B/A 原始 trace](artifacts/serving_greedy_sampler_20261118/evidence.zip) 逐步对照。三组都有 64 次相同 cuBLAS GEMV，每次在同一 GPU stream 上先于采样开始。候选组 GPU kernel 累计 **85.47 ms**，单次中位数 **1.336 ms**，GEMV 结束到采样开始的中位间隔 **12.480 μs**。同一次请求中，上一轮替换采样链节省约 **0.82 ms**。

CUDA correlation ID 在原版关联到 `aten::linear → aten::matmul → aten::mm`。此 trace 的 CPU 事件没有记录输入维度。GPU launch 的 `grid=(9496,1,1)`、`block=(8,16,1)` 与 `9496 × 16 = 151936` 的词表规模吻合。结合源码里“取最后一行 hidden state → `compute_sample_logits` → `lm_head` → sampler”的顺序，将该 GEMV 归因到全词表投影。Qwen 配置为 hidden size 896、词表 151936，且输入 embedding 与 LM head 共享权重。 [vLLM GPU ModelRunner](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/v1/worker/gpu/model_runner.py#L1706) · [vLLM Qwen2 LM head](https://github.com/vllm-project/vllm/blob/be09292f0904ae594c5eeca401a926baefb90be5/vllm/model_executor/models/qwen2.py#L512) · [Qwen 模型配置](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json)

每步单行投影 `[1,896] × [896,151936]` 涉及约 **259.66 MiB** FP16 权重。该数值是张量字节数。实际 DRAM 流量需要硬件计数器测量。先在本地 3050 Ti 将同一输入复制到 2、3、4、8、16、32 行并保留首行输出，探查切换 cuBLAS 路径的可能性。原单行约 1.581 ms，复制后的最快点约 1.570 ms，另外一次 `torch.mv` 亦约 1.570 ms。简单复制的收益幅度很小，且测试输入的 FP16 logits 最大差值为 0.0625。

## 候选实现

```text
Decode hidden state
        ↓
全词表 INT8 点积，给每个 token 计算分数上下界
        ↓
只读仍可能胜出的 FP16 权重行，更新分数上下界
        ↓
赢家的下界严格大于其他 token 的上界？
        ├─ 是 → 返回赢家 token ID
        └─ 否 → 完整 FP16 GEMV + argmax
```

量化误差的基础界为 `|w·x − ŵ·x| ≤ ‖w−ŵ‖₂ × ‖x‖₂`。实现对固定的 896 元点积加浮点裕量，并在 FP16 输出精度下比较区间。它保留原 FP16 权重，加上约 131.57 MiB 的 INT8 索引和元数据。与 cuBLAS 的 token 一致性由逐输入对照验证。遇到未通过区间检查的输入会在筛选之后重跑原整词表投影。

## 本地实验方法

RTX 3050 Ti Laptop 4 GiB、WSL、PyTorch 2.7.1+cu118、Triton 3.3.1。使用固定版本的真实 Qwen 权重，按服务实验的 FP16 配置转换。Transformers 4.51.3 用 8 条中英短提示词逐条生成。每条采集 32 个单 token Decode hidden state，合计 256 个，排除 Prefill。通过固定生成长度获得等量样本。对每个输入按 A/B、B/A 交替顺序比较原版 `argmax(x @ W.T)` 与候选，并在每条路径结束后同步。每次都比对 token ID，额外检查全零输入的并列回退。计时只包含 LM head 到 token ID，包含候选的 CPU/GPU 同步。独立 CUDA event 计时在代表性输入上重复，用于拆解快路径和回退开销。

两次实验均是每种 block 配置 **256/256 token ID 一致**，其中 **245/256** 走快路径，**11/256** 回退。下面用每个输入的整条路径 wall time 统计，单位为 ms，含快路径和回退。

| 轮次 | 每块词表行数 | 平均 A → B | P50 A → B | P95 A → B |
|---|---:|---:|---:|---:|
| 1 | 8 | 1.829 → 1.664 | 1.590 → 1.495 | 2.823 → 2.757 |
| 1 | 16 | 1.886 → 1.947 | 1.653 → 1.817 | 2.646 → 3.382 |
| 1 | 32 | 1.883 → 1.740 | 1.572 → 1.550 | 3.569 → 3.134 |
| 2 | 8 | 1.849 → 1.925 | 1.594 → 1.705 | 2.613 → 3.320 |
| 2 | 16 | 1.819 → 1.805 | 1.565 → 1.590 | 2.511 → 3.249 |
| 2 | 32 | 1.795 → 1.877 | 1.563 → 1.627 | 2.463 → 3.415 |

CUDA event 计时中，32 行配置的代表性快路径在两轮分别比对应基线耗时低 **26.0%** 和 **17.9%**，回退均约 **3.5 ms**。逐样本实际延迟的收益随轮次变化，第二轮所有配置的 P95 均上升。额外权重占用和需要主机同步才能决定是否回退，也增加了接入 vLLM CUDA Graph 的成本。本轮将方案停在原型，保留服务实现与此前验证的 Attention 优化。数据只覆盖该模型、此提示词集和本机单行投影，服务 TPOT 需要在完整端到端实验中单独验证。 [首轮 JSON](artifacts/lm_head_screen_20261118/qwen_decode_run1.json) · [复测 JSON](artifacts/lm_head_screen_20261118/qwen_decode_run2.json)

后续用等大小读取对照验证了权重读取的代价，并实测了可捕获为 CUDA Graph 的 12 位无损表示。 [访存归因与无损原型](local_3050ti_lm_head_traffic_20261118.md)

### 复现

准备 [Qwen 固定版本本地快照](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)，包含模型配置、分词器、生成配置和 `model.safetensors`。本轮 checkpoint SHA256 为 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`。

```bash
python -m pip install 'transformers==4.51.3'
python benchmarks/bench_lm_head_screen.py \
  --decode-snapshot dist/qwen05b_snapshot \
  --output dist/lm_head_screen_qwen_decode.json
```
