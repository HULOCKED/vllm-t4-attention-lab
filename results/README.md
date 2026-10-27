# Results

The JSON files in this directory are raw benchmark outputs. They are kept
with the command parameters so later changes can be compared against the same
measurement protocol.

## `rmsnorm_baseline_long.json`

Exploratory local microbenchmark on an RTX 3050 Ti Laptop GPU:

```text
PyTorch: 2.7.1+cu118
dtype:   float16
warmup:  100 calls
trials:  10 x 100 iterations
timer:   CUDA events
```

The reference is eager `x + residual` followed by
`torch.nn.functional.rms_norm`. The Triton implementation performs both
operations in one functional kernel and returns a new tensor. It does not yet
implement vLLM's in-place residual semantics.

| rows | reference us | Triton us | reference/Triton |
|---:|---:|---:|---:|
| 1 | 118.65 | 29.22 | 4.06x |
| 8 | 111.43 | 28.49 | 3.91x |
| 32 | 122.04 | 27.54 | 4.43x |
| 128 | 176.73 | 27.30 | 6.47x |
| 512 | 554.76 | 71.75 | 7.73x |

These numbers are a local kernel signal only. They do not establish a vLLM
serving speedup. The next validation must cover in-place semantics, more dtypes
and shapes, profiler evidence, and a real vLLM call path.

Additional shape sweeps used rows `1,32,128,512` and hidden sizes `1024,3072,4096,6144`.
The exploratory speedup ranges were approximately `2.0x--7.8x` for FP16 and
`3.1x--7.9x` for BF16. The largest absolute errors were `0.0078125` for FP16
and `0.0625` for BF16. Small-row cases show more timing noise, so these ranges
are screening results rather than final performance claims.

The local in-place semantic check also passed for FP16 and BF16. Its contract
was tested as `residual <- x + residual` and `x <- RMSNorm(x + residual)`;
this matches the vLLM v0.23.0 custom-op contract found in the workspace for
the contiguous, no-variance-size path.

The current PyTorch reference is intentionally an eager decomposition. The
workspace vLLM source already contains a CUDA fused add + RMSNorm kernel with
alignment-aware width-8 vectorization and a token-count-dependent block size.
Therefore these results are evidence that fusion is worthwhile, not evidence
that this simple Triton kernel beats vLLM. A real optimization claim requires
an A/B against the vLLM CUDA kernel in a compatible build, followed by a
service-level measurement.

The reusable A/B entry point is `benchmarks/bench_vllm_c_kernel.py`. On the
local kernel-only venv it stops with an explicit missing-vLLM error; this is
intentional, so a cloud run cannot silently use the eager baseline by mistake.

The `benchmarks/tune_rmsnorm_warps.py` sweep shows that no single
`num_warps` value wins across all tested rows, hidden sizes, and dtypes. The
current 4/8 heuristic is therefore only a starting point; a later version can
use shape-aware selection or Triton autotuning after comparison with vLLM's
CUDA kernel.

## Inductor comparison

`benchmarks/bench_compiled_rmsnorm.py` adds a stronger local baseline by
running the same eager decomposition through `torch.compile`/Inductor. For
hidden size 4096 and FP16, the median device times were:

| rows | eager us | Inductor us | hand-written Triton us | Inductor/Triton |
|---:|---:|---:|---:|---:|
| 1 | 100.29 | 67.30 | 28.96 | 2.32x |
| 128 | 177.15 | 59.17 | 30.49 | 1.94x |
| 512 | 563.38 | 178.22 | 71.78 | 2.48x |

For BF16 at rows=128, the corresponding values were 171.50 us, 63.10 us,
and 29.96 us. The eager comparison therefore overstates the custom-kernel
advantage; Inductor is the more meaningful local software baseline until the
vLLM CUDA custom op is available.

## T4 vLLM CUDA A/B

The first real vLLM A/B ran on a Tesla T4 with vLLM 0.32.0 and PyTorch
2.13.0+cu130. The vLLM CUDA kernel was faster for every tested FP16 shape.
Across all 12 shapes, Triton was about 1.06x--2.21x slower than vLLM. The
outputs were correct: residual error was zero and x max absolute error was at
most 0.0078125. The pasted notebook output contains summary medians but not
the raw per-trial arrays; the summary is preserved in
`vllm_t4_ab_fp16_summary.json`.

The next experiment exposes Triton `num_warps` to this A/B harness and tests
8, 16 and 32 warps on T4. vLLM's small-token CUDA path uses a much larger
block and width-8 vectorized loads, so this sweep tests the leading mechanism
hypothesis rather than changing the semantic contract.

The follow-up with `num_warps=16` and 8-element contiguous/alignment hints did
not change the conclusion: vLLM remained faster for all 12 shapes. Triton was
closest at `(128, 6144)` (57.34 us vs 55.15 us) and remained about 1.9--2.2x
slower for the smallest rows. This is the stop condition for this simple
RMSNorm candidate on T4; further work should move to end-to-end profiling and
another vLLM execution hotspot.

The first `torch.profiler` attempt on this WSL installation reported
`CUPTI_ERROR_NOT_INITIALIZED` and produced CPU-only tables. Those outputs were
discarded; they must not be interpreted as CUDA kernel evidence. Until CUPTI is
fixed or a cloud profiler is used, device timings in this directory come from
CUDA events only.
