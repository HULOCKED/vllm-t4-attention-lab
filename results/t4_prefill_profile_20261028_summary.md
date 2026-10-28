# T4 prefill/decode mixed profile — 2026-10-28

## Environment

- GPU: Tesla T4, 15 GiB
- Compute capability: 7.5
- PyTorch: 2.13.0+cu130
- vLLM: 0.32.0
- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- `max_model_len`: 2048

## Workload

Four successful requests were profiled. Each request used a long repeated prompt and `max_tokens=8`.

The trace contains both prefill and decode work. Shape counts show one full long prompt of about 1235 tokens, three short incremental shapes of 19 tokens, and 32 decode lm_head calls. The repeated prompt structure likely allowed prefix-cache reuse, so this should be labeled as a mixed workload rather than a pure prefill benchmark.

## CUDA profile

| entry | Self CUDA | CUDA share | calls |
|---|---:|---:|---:|
| `kernel_unified_attention` | 270.804 ms | 55.44% | 768 |
| `vllm::unified_attention_with_output` | 251.821 ms | 51.55% | 96 |
| `aten::mm` | 94.320 ms | 19.31% | 320 |
| `gemv2T_kernel_val` | 60.213 ms | 12.33% | 1344 |
| `internal::gemvx::kernel` | 42.577 ms | 8.72% | 32 |
| `internal::gemvx::kernel` | 26.523 ms | 5.43% | 672 |
| Tensor Core GEMM 128x128 | 24.823 ms | 5.08% | 24 |
| Tensor Core GEMM 256x128 | 14.925 ms | 3.06% | 48 |
| fused add/RMSNorm groups | 7.015 ms | 1.44% | 768 each |

Self CUDA total was 488.499 ms. The attention wrapper and kernel are parent/child events and must not be added together.

## Conclusion

Attention remains the dominant hotspot in this mixed T4 workload. RMSNorm is a low-share path and remains below the optimization threshold. The profile is valid and was backed up to Google Drive under `vllm_project_backup/prefill_20261028_051527`.

A pure prefill run with unrelated prompts would improve phase isolation, but it is optional after the Colab quota is restored.
