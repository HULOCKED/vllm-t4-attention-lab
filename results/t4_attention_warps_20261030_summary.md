# T4 attention num_warps experiment — 2026-10-30

## Scope and environment

- Tesla T4 (SM75), vLLM 0.32.0, PyTorch 2.13.0+cu130, Triton 3.7.1.
- Synthetic FP16 causal GQA: 14 Q heads, 2 KV heads, head dimension 64.
- Page size 16, strided Q view from QKV storage, logical BHND packed KV storage.
- Independent source copies override only `launch_num_warps`; installed vLLM remains unchanged.
- `BLOCK_M=16` and the original tile-size selection remain unchanged.

## Correctness

Baseline and warps=2/4/8 passed all 8 fixtures, each repeated 3 times, against
explicit FP32 dense attention. Fixtures include odd lengths, prefix context,
multiple sequences, and permuted physical pages. The fixed tolerance is
`abs(error) <= 0.002 + 0.01 * abs(reference)`.

The maximum observed absolute error was 0.0010221004. These tests do not
establish all-input correctness or the absence of memory races.

## CUDA-Graph GPU timings

Each graph contains 8 attention calls. Each of 7 interleaved timing rounds
measures 2 replays using CUDA events and divides by 16. No allocation, dense
reference computation, or JIT compilation is included in the timed region.

| Query length | Configuration | Median us | Min–max us | Median paired speedup |
|---|---|---:|---|---:|
| 951 | Original | 2535.298 | 2530.858–2772.106 | 1.000x |
| 951 | warps=4 | 2537.156 | 2533.186–2561.806 | 1.000x |
| 951 | warps=8 | 2835.012 | 2831.182–2868.402 | 0.894x |
| 951 | warps=2 | 1567.570 | 1553.336–1719.008 | 1.615x |
| 964 | Original | 2600.994 | 2597.668–2607.098 | 1.000x |
| 964 | warps=4 | 2599.290 | 2596.390–2603.504 | 1.001x |
| 964 | warps=8 | 2898.746 | 2896.368–2901.170 | 0.897x |
| 964 | warps=2 | 1606.652 | 1595.010–1616.046 | 1.618x |

`warps=2` reduces median kernel time by about 38.2% on these two fixtures.
The warps=4 control is consistent with the original default launch. This is
an initial single-operator result, not a measured serving speedup.

## Evidence and next gate

The user reported `status: PASS` and successful SHA256 backup verification.
Raw samples, script and source variants are in Google Drive:

```text
MyDrive/vllm_project_backup/attention_warps_20261030_044216_404368_utc
```

Raw files were subsequently imported in `artifacts/attention_20261030/evidence.zip`
and checked by the [local audit](artifacts/attention_20261030/audit.md).
The extended-validation and serving reports now cover the following gates.
Reduced synchronization, resource pressure, or different generated layouts
remain mechanism hypotheses; timings alone do not establish the mechanism.
