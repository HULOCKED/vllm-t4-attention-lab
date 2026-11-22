# Qwen Decode 的 RoPE 与分页 KV 写入融合

复查 Qwen2.5-0.5B FP16 原版的两个独立 T4 trace。两个 trace 各有 8 个单路 Decode 步，每步 24 次 RoPE 和 24 次 KV 写入。A1 的两个 kernel 合计每步平均 129.24 µs，A2 为 132.73 µs。候选保留已有投影，在一个 Triton kernel 中完成 Q/K 旋转和分页 K/V 写入。Q/K 以 FP32 运算，旋转结果舍入为 FP16 后写入。slot 为负时仍执行位置旋转，跳过 KV 写入。上游文档记录的 RoPE 与 KV 写入融合采用 ROCm/AITER。 [原版 T4 trace](artifacts/gate_up_swiglu_20261119/t4_serving_aba.zip) · [vLLM 融合文档](https://docs.vllm.ai/en/stable/design/fusions/) · [CUDA RoPE 源码](https://github.com/vllm-project/vllm/blob/main/csrc/pos_encoding_kernels.cu)

## T4 原生算子对照

固定 vLLM wheel `be09292f0`、PyTorch 2.14.0+cu130、Triton 3.8.0。连续 NHD cache 形状为 `[8,16,2,64]`。对照直接调用 wheel 的 `rotary_embedding` 和 `reshape_and_cache_flash`。1、3、8 个 token 共 7 组输入，分别测 4 与 8 warps。14 个对照均逐位一致，覆盖了 QKV、写入后的整个 K/V cache、负 slot 和页边界。计时为同一 CUDA Graph 上 24 组单 token 操作，9 轮交错测量取中位数。

| 路径 | 每 24 层算子组合的延迟 | 相对原生两次启动的降幅 |
|---|---:|---:|
| vLLM 两个 CUDA kernel | 179.05 µs | |
| Triton 融合，4 warps | 79.75 µs | 55.46% |
| Triton 融合，8 warps | 81.90 µs | 54.26% |

首三个测量轮次比后续多数轮次慢，两个路径均保留了所有样本。以上为独立的算子微基准。服务上的逐 token 输出和 TPOT 需要用完整链路验证。 [T4 原始数据](artifacts/rope_kv_decode_20261121/t4_dense_native.json)

## 实际 cache 步幅与 CUDA Graph 重放

位置寻址按 `slot // 16` 找页，再用 `slot % 16` 找页内位置。K/V 分别使用各自的页、slot、head 步幅。此前 T4 服务记录中的 K/V 步幅为 `(4096,256,128,1)`。这一布局在本机通过共享存储的 K/V 视图复现，并与 PyTorch 参考逐位对照。测试把同一张已捕获的 CUDA Graph 用于不同 position 和 slot，包含 15→16 的跨页切换、末尾 slot 和负 slot。每次比较整个 K/V cache，以检查目标槽与其他缓存位置。 [实际服务布局](t4_attention_e2e_aba_20261030_summary.md#correctness-and-actual-path-evidence)

| RTX 3050 Ti 的 cache 步幅 | eager 逐位对照 | 同一张 Graph 动态重放 | 两阶段 Triton | 融合 4 warps |
|---|---:|---:|---:|---:|
| `(2048,128,64,1)` | 14/14 | 4/4 | 61.08 µs | 42.66 µs |
| `(4096,256,128,1)` | 14/14 | 4/4 | 61.22 µs | 41.67 µs |

交错布局在独立微基准中节省 19.54 µs。此表使用 RTX 3050 Ti 和两阶段 Triton 对照。交错布局的原生算子对照与服务回归仍待 T4。 [本机连续布局](artifacts/rope_kv_decode_20261121/local_dense.json) · [本机交错布局](artifacts/rope_kv_decode_20261121/local_interleaved.json)

## 复现

```bash
python benchmarks/bench_rope_kv_decode.py --layout interleaved --output dist/rope_kv_interleaved.json
python cloud/make_rope_kv_decode_colab.py --output dist/rope_kv_decode_colab.py
```

Colab 入口依次运行两个 cache 布局并打印 JSON。已安装固定版本 vLLM 时，微基准也可添加 `--native-vllm` 直接使用其 CUDA 算子作对照。
