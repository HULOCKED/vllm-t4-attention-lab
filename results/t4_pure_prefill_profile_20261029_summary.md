# T4 pure prefill profile — 2026-10-29

## Environment

- GPU: Tesla T4, 15 GiB, compute capability 7.5
- PyTorch: 2.13.0+cu130
- vLLM: 0.32.0
- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- `max_model_len`: 2048

## Workload

Four requests used different random prefixes and generated one token each. The `aten::mm` shapes show input lengths from 1978 to 2004 tokens, so this run represents long-context prefill without the prefix-cache reuse seen in the earlier mixed workload.

The attention call count was 96, matching 4 requests × 24 transformer layers. The lm_head shape appeared only 4 times, matching one generated token per request.

## CUDA profile

| entry | Self CUDA | CUDA share | calls |
|---|---:|---:|---:|
| `kernel_unified_attention` | 1.307 s | 86.41% | 96 |
| `aten::mm` | 151.151 ms | 9.99% | 292 |
| Turing Tensor Core GEMM 128x128 | 136.425 ms | 9.02% | 216 |
| Turing Tensor Core GEMM 128x256 ReLU | 12.637 ms | 0.84% | 96 |
| Turing Tensor Core GEMM 128x256 | 9.251 ms | 0.61% | 72 |
| fused add/RMSNorm paths | about 11.3 ms | about 0.75% | 96 each |

Self CUDA total was 1.513 s. `vllm::unified_attention_with_output` is the enclosing attention wrapper and must not be added to `kernel_unified_attention`.

## Conclusion

For long-context prefill on the T4, unified attention is the dominant execution bottleneck by a wide margin. The earlier RMSNorm and lm_head candidates are not appropriate end-to-end targets for this phase. Any attention optimization must first reproduce the same 1978–2004-token workload and compare correctness, kernel time, and end-to-end latency against this baseline.
