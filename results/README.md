# Results

## Same-input CUDA FA2 comparison — 2026-11-04

[CUDA comparison](t4_attention_flashinfer_20261104_summary.md): matching CUDA 13.0
compiler/header versions and the SDK linker layout resolved the JIT failures.
The existing FlashInfer FA2 implementation passed 84 variant checks and 588
interleaved GPU samples over 28 inputs. The q964 Triton/CUDA paired kernel ratio
was about 28.6x. This is an isolated-kernel result, not a serving speedup.
Raw evidence, SDK diagnostics and offline audits are saved locally.
The subsequent 144-sample native `LLM.generate` A/B/A observed median latency
reductions of 34.3%/58.9%/75.0% at 512/964/2001 tokens. Selected outputs passed
and the backend source was restored. q128 baseline drift exceeded 10%, so
its performance result is not considered stable. These are native-engine
wall times, separate from the earlier HTTP latency measurements.
The real q964 FA2 launch was also matched exactly to its SM75 SASS function,
which contains 272 static HMMA instructions. The binary, disassembly, trace
and offline audit are preserved locally; this is not a utilization measurement.

## SM75 compiler-path investigation — 2026-11-03

[PTX evidence](t4_attention_codegen_20261103_summary.md): real baseline and
two-warp Attention kernels on T4 contain FMA and no MMA instructions. An
identical minimal FP16 dot compiled for SM80 emits MMA; the SM80 control was
not executed. This explains a deeper limitation beyond warp tuning.
At this historical stage the CUDA FlashInfer comparison had no timing result: its first JIT failed
with a compiler/header version mismatch. Diagnostics and successful PTX
evidence are verified locally. Colab then reached its GPU usage limit;
the [checkpoint](../cloud/attention_gpu_checkpoint_20261103.md) records that stage.
The completed comparison is the November 4 report above.

## Pinned upstream wheel: kernel and serving — 2026-11-03

[Exact-commit report](t4_attention_upstream_e2e_20261103_summary.md): the official
`be09292f0` wheel with torch 2.14 / Triton 3.8 passed 56 kernel variant checks,
392 GPU timings and 144 serial HTTP A/B/A samples. Matched kernels were
1.36–1.79x faster; HTTP median latency fell 14.4%/22.7%/28.7% at
512/964/2001 input tokens. q128 remains unstable. Actual service launch traces,
output checks and source restoration passed. The environment, kernel and
serving evidence are verified locally; this run has no persistent Drive copy.
This uses a complete official wheel, not a source build or the full upstream
test suite. Earlier stage reports below retain their original scopes.

## Pinned upstream Attention file — 2026-11-03

[GPU file validation](t4_attention_upstream_file_20261103_summary.md): 28 inputs,
56 variant checks and 392 timing samples passed using the pinned upstream
Attention file with wheel dependencies. Matched cases were 1.34–1.82x faster.
This is not a complete upstream build, split-K regression suite or serving result.
The evidence ZIP is verified locally; Drive backup was unavailable for this run.

## Query boundaries and KV prefixes — 2026-11-03

[Boundary study](t4_attention_boundaries_20261103_summary.md): 28 synthetic inputs,
84 variant correctness/launch checks and 588 graph-timing samples passed.
Eleven nonzero-prefix fixtures explicitly hit the clean two-warp policy.
This adds isolated-kernel coverage, not HTTP or upstream-main validation.
Immutable ZIP, offline audit and raw CSV are in `artifacts/attention_boundaries_20261103/`.

## Clean attention repeat — 2026-11-01

[Clean candidate report](t4_attention_clean_repeat_20261101_summary.md): eight GPU
preflight cases, 144 serial HTTP samples, three actual-server launch traces,
and source restoration passed. At 512/964/2001 input tokens the observed
median latency reductions were 13.6%/22.1%/28.4%; q128 has no stable benefit.
The [offline audit](artifacts/attention_clean_20261101/audit.md) verifies the
23-file ZIP and recomputes results from raw responses. This is the specific
log-free candidate's serving result, separate from the initial instrumented run.

## Current attention results — 2026-10-30

- [Initial warp sweep](t4_attention_warps_20261030_summary.md): isolated
  original/2/4/8-warps comparison; warps=2 is the candidate.
- [Extended validation](t4_attention_warps2_validation_20261030_summary.md):
  23 correctness fixtures, 13 timed fixtures, 1.55–1.73x kernel speedup.
- [Serving A/B/A](t4_attention_e2e_aba_20261030_summary.md): warmed serial
  single-token HTTP requests; about 28.3% lower latency at 2001 input tokens.

The [local audit](artifacts/attention_20261030/audit.md) independently
recomputed the current results from the imported ZIP, verified all 50 files
and 28 nested manifest entries, and checked output tokens and selected
logprobs. The canonical ZIP, 96-row HTTP CSV and audit JSON are in
`artifacts/attention_20261030/`. No timed-region JIT warnings were found
by server access-log order. The q128 latency distributions overlap, so
the small observed difference is not established as a stable gain.

Some earlier JSON files contain summaries rather than per-trial observations;
check each report before treating a file as raw data. Metrics and scopes
remain separate so kernel speedups are not described as serving speedups.

## Historical RMSNorm experiments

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
