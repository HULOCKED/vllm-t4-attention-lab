# T4 prefill profile summary

Source: user-collected vLLM 0.32.0 PyTorch profiler summary for
`Qwen/Qwen2.5-0.5B-Instruct`, Tesla T4, multiple long-prompt requests with
short outputs.

The prefill profile is valid and shows a different bottleneck from decode:

| entry | self CUDA | calls | interpretation |
|---|---:|---:|---|
| `kernel_unified_attention` | 189.083 ms | 384 | dominant prefill attention kernel |
| `vllm::unified_attention_with_output` | 176.406 ms | 48 | attention wrapper/dispatch path |
| `aten::mm` | 58.570 ms | 88 | prefill matrix multiplications |
| `gemv2T_kernel_val` | 32.347 ms | 672 | linear/GEMV work in the mixed workload |
| `gemvx` | 23.664 ms | 16 | another linear path |
| `turing_fp16_s1688gemm_fp16_256x128` | 21.225 ms | 24 | Tensor Core GEMM |
| `turing_fp16_s1688gemm_fp16_128x128` | 13.646 ms | 48 | Tensor Core GEMM |
| fused SiLU/slice | 6.724 ms | 408 | activation paths |
| fused add/RMSNorm | 4.668 ms | 792 | normalization paths |

The enclosing `execute_context_*` ranges are wrappers and must not be added
to their child kernels. The next experiment should compare supported attention
backends on the same fixed prompt workload before attempting a custom
attention kernel.
