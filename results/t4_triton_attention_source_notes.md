# vLLM 0.32 TRITON_ATTN source notes — T4

## Observed model configuration

- Qwen2.5-0.5B-Instruct
- `num_query_heads = 14`
- `num_kv_heads = 2`
- `head_size = 64`
- `num_queries_per_kv = 14 / 2 = 7`
- FP16 KV cache on Tesla T4

## Source path

The backend calls `unified_attention()` from:

```text
vllm/v1/attention/backends/triton_attn.py
vllm/v1/attention/ops/triton_unified_attention.py
```

Before the call, the logical KV cache is received as:

```text
(B, H, N, 2 * head_size)
```

and split after a transpose into key and value views. The unified kernel receives paged KV cache pointers, block tables, sequence lengths and cumulative query lengths.

## Current launch configuration

From `triton_unified_attention.py`:

```python
BLOCK_M = 16  # num_queries_per_kv <= 16
BLOCK_Q = BLOCK_M // num_queries_per_kv  # 16 // 7 = 2
```

The special tuned branch changes `BLOCK_M` to 32 and sets `num_warps=8`, `num_stages=2` only when `head_size == 256`, `max_seqlen_q > 1`, `num_queries_per_kv <= 16`, and the device is in the SM100 family. It does not trigger on the T4 path.

For the long-input prefill workload, the launch uses the 2D grid:

```text
(total_num_q_blocks, num_kv_heads)
```

The current T4 path therefore uses the generic Triton configuration and leaves `num_warps`/`num_stages` unspecified for Triton defaults. The backend A/B result showed `TRITON_ATTN` and `FLEX_ATTENTION` within 0.08% on the same workload, so backend selection has no material gain.

## Optimization implication

A useful next kernel experiment would require an explicit T4-specific configuration or a source-level change to the unified attention launch. It must preserve the `num_queries_per_kv=7` grouping, paged KV cache addressing, causal masking and the 2D prefill path. A blind change to `BLOCK_M` or `num_warps` is not yet justified without a correctness harness and a shape-matched benchmark.
