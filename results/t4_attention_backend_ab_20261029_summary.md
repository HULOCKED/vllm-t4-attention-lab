# T4 attention backend A/B — 2026-10-29

## Workload

The two runs used the same saved prompt workload from `attention_ab_workload.json`. The `aten::mm` shape counts are identical, including input lengths 951, 953 and 964 tokens, 4 lm_head calls, and the same per-layer projection calls.

Both runs used Tesla T4, FP16, Qwen2.5-0.5B-Instruct, four warmup requests, four profiled requests, and one generated token per request.

## Result

| backend | attention kernel | attention CUDA | Self CUDA total |
|---|---|---:|---:|
| `FLEX_ATTENTION` | `triton_tem_fused_flex_attention_0` | 297.963 ms (74.45%) | 400.199 ms |
| `TRITON_ATTN` | `kernel_unified_attention` | 297.061 ms (74.17%) | 400.529 ms |

Other operator totals were also close:

- `aten::mm`: 75.633 ms for FLEX, 77.965 ms for TRITON_ATTN.
- Tensor Core GEMM 128x256: 43.383 ms for FLEX, 44.865 ms for TRITON_ATTN.
- Tensor Core GEMM 128x128: 26.786 ms for FLEX, 27.630 ms for TRITON_ATTN.

The total difference was 0.330 ms, about 0.08%, which is within normal run-to-run noise for this short profile. It is not evidence that FLEX_ATTENTION is faster.

## Backend constraints

- FlashInfer kernels were disabled because the vLLM environment did not contain `flashinfer-cubin` and did not have `nvcc`/`ninja` available.
- `FLASH_ATTN` was rejected on the T4 because compute capability 7.5 is unsupported by this vLLM build.
- vLLM selected `TRITON_ATTN` by default from `TRITON_ATTN` and `FLEX_ATTENTION`.

## Conclusion

Changing the supported attention backend does not provide a material speedup for this workload. The attention phase remains the dominant hotspot, but backend selection has reached a stop condition. A further gain would require changing the attention kernel implementation or its execution/layout path, followed by correctness and end-to-end validation.
