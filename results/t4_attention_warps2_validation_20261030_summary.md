# T4 warps=2 extended validation — 2026-10-30

## Observed results

Tesla T4, vLLM 0.32.0, PyTorch 2.13.0+cu130, Triton 3.7.1.
All 23 synthetic fixtures passed the fixed FP32-reference correctness check
for both the original launch and warps=2, with 3 repetitions per fixture.
The maximum reported absolute error was 0.0011284351. Coverage includes
additional random seeds, prefix/multiple-sequence cases, page sizes 16/32,
and BHND/BNHD physical storage. The BNHD cases also use contiguous Q, so
those cases change both Q and KV layout rather than isolating one variable.

Each timing uses CUDA events around graph replay, 16 calls per sample,
7 interleaved rounds. Values describe GPU time per attention call, not HTTP
latency, TTFT, service throughput, or achieved occupancy.

| Fixture | Original us | warps=2 us | Median paired speedup |
|---|---:|---:|---:|
| q128 | 117.504 | 67.990 | 1.729x |
| q512 | 874.086 | 566.090 | 1.547x |
| q951 | 2535.674 | 1566.498 | 1.618x |
| q953 | 2548.488 | 1575.234 | 1.617x |
| q964 | 2600.144 | 1603.688 | 1.621x |
| q1024 | 2917.712 | 1788.540 | 1.629x |
| q2001 | 10813.724 | 6476.812 | 1.670x |
| q951, page32 | 2540.458 | 1562.872 | 1.626x |
| q951, BNHD | 2533.438 | 1565.758 | 1.619x |
| q964, page32 | 2603.064 | 1603.904 | 1.623x |
| q964, BNHD | 2597.708 | 1603.222 | 1.621x |
| q2001, page32 | 10829.706 | 6478.652 | 1.670x |
| q2001, BNHD | 10816.074 | 6480.566 | 1.670x |

## Compiled resources at q951

| Resource | Original, page16 | warps=2, page16 | Original, page32 | warps=2, page32 |
|---|---:|---:|---:|---:|
| Warps per CTA | 4 | 2 | 4 | 2 |
| Registers per thread | 200 | 233 | 214 | 251 |
| Triton n_spills | 0 | 0 | 0 | 0 |
| Shared memory bytes | 12288 | 12288 | 12288 | 12288 |
| Pipeline stages | 3 | 3 | 3 | 3 |

Grid [476, 2], BLOCK_M=16, BLOCK_Q=2 and TILE_SIZE=32 are unchanged.
The BNHD resource counts match the page16 BHND counts above.

Spill elimination is not supported by these observations: both variants
report zero spills. For page16, the unrounded per-CTA register demand is
200*128=25600 versus 233*64=14912. Turing has 65536 32-bit registers per SM.
Ignoring register allocation granularity and other limits, this suggests
a register-bound CTA capacity change from 2 to 4. It does not establish
achieved occupancy: the corresponding resident warp count could still be
8 in both cases. More independent query blocks in flight and changes in
generated layouts/synchronization remain plausible mechanisms.

Architecture reference:
[NVIDIA Turing tuning guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html#occupancy).
PTX was saved for inspecting generated code. No Nsight hardware counters
have been captured for this comparison.

## Evidence and next gate

User-supplied stdout reports PASS and successful backup SHA256 verification:

```text
MyDrive/vllm_project_backup/attention_warps2_validation_20261030_045105_871780_utc
```

Raw files have since been imported in `artifacts/attention_20261030/evidence.zip`
and verified by the [local audit](artifacts/attention_20261030/audit.md).
The subsequent [serving A/B/A](t4_attention_e2e_aba_20261030_summary.md)
tests a guarded candidate with fixed token IDs, prefix caching disabled,
warm HTTP timings, token/logprob comparisons and source restoration.
