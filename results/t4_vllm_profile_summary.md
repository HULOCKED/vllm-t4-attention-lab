# T4 vLLM profile summary

Source: user-collected vLLM 0.32.0 PyTorch profiler summary for
`Qwen/Qwen2.5-0.5B-Instruct`, Tesla T4, 10 profiled engine iterations.

The table below is the profiler's `Self CUDA` ranking. The enclosing
`execute_context_0(0)_generation_1(1)` range is a CUDA-graph/engine context and
must not be added to its child kernels; doing so would double count time.

| entry | self CUDA | calls | interpretation |
|---|---:|---:|---|
| `gemv2T_kernel_val` | 28.849 ms | 480 | GEMV-like linear work, largest concrete kernel group |
| `aten::mm` / `internal::gemvx` | 20.031 ms | 10 | large matrix multiplication path |
| `internal::gemvx` | 11.989 ms | 240 | another GEMV-like linear group |
| `kernel_unified_attention` | 3.188 ms | 240 | attention kernel |
| `triton_per_fused_fused_add_rms_norm_2` | 1.638 ms | 240 | fused add/RMSNorm path |
| `triton_per_fused_fused_add_rms_norm_0` | 1.373 ms | 240 | another fused add/RMSNorm path |
| `reduce_segments` | 1.350 ms | 240 | reduction/helper path |
| `reshape_and_cache_kernel_flash` | 1.051 ms | 240 | KV cache write path |
| `triton_poi_fused_mul_silu_slice_1` | 1.016 ms | 240 | fused activation/slice path |

The profiler summary does not include enough input-shape information to name
the exact model layers. The next step is to parse the compressed trace and
group GEMV/MM events by input shapes and phase. This determines whether the
best target is a decode GEMV path, a prefill GEMM path, or a scheduling/layout
issue around those kernels.

This profile is a hotspot investigation, not a benchmark result: profiling
adds overhead, the workload is small, and the enclosing context range must not
be summed with child kernels.
