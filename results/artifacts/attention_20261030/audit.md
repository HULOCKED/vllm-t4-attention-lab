# Local attention evidence audit

- Archive SHA256: `aa5de4c53be3e2dc575d4305730eac1aacce292d163e6bf5d7036d7e1d047f24`
- Verified files: 50; nested manifest checks: 28.
- Model revision: `7ae557604adf67be50417f59c2c2f167def9a775`.
- All local benchmark scripts match executed snapshots byte for byte: True.
- Generated tokens and selected-token logprobs rechecked, including warmup and decode smoke.

## HTTP samples

Ranges below are min–max across 8 samples per phase. No samples were excluded.

| Input | A1 median [range] ms | B median [range] ms | A2 median [range] ms | Speedup | B below every baseline sample? |
|---:|---|---|---|---:|---|
| 128 | 29.439 [26.177, 34.113] | 28.350 [26.530, 30.898] | 29.652 [26.933, 36.839] | 1.042x | False |
| 512 | 42.864 [40.970, 43.747] | 36.466 [34.015, 37.785] | 43.865 [42.004, 48.284] | 1.189x | True |
| 964 | 101.364 [99.466, 103.535] | 79.913 [75.628, 82.452] | 102.155 [100.308, 104.171] | 1.273x | True |
| 2001 | 325.905 [323.512, 329.634] | 235.226 [232.755, 238.775] | 329.959 [327.146, 332.006] | 1.394x | True |

q128 distributions overlap; this short-input effect is not established as a stable gain.
The sample ranges at q512/q964/q2001 are separated in this run; independent reruns are still needed.

## Log audit

JIT regions are inferred from access-log response order. The first 9 completions are 8 warmups and one decode smoke request.

- A1_baseline: 41 successful POSTs; JIT warnings: 1, in timed region: 0; ERROR/Traceback events in timed region: 0.
- B_warps2: 41 successful POSTs; JIT warnings: 1, in timed region: 0; ERROR/Traceback events in timed region: 0.
- A2_restored: 41 successful POSTs; JIT warnings: 1, in timed region: 0; ERROR/Traceback events in timed region: 0.

This ordering check is not a hardware-counter measurement or proof that every compiler event was logged.

## Earlier profiler traces

Only Chrome trace GPU events with category `kernel` are summed, avoiding CPU-wrapper double counting.

- triton_attention_ab_20261029_043916/rank0.1793248755248554969.pt.trace.json.gz: 96 attention calls, 297.061 ms attention / 400.400 ms all GPU kernels.
- flex_attention_20261029_042828/rank0.1793248107428940452.pt.trace.json.gz: 96 attention calls, 297.963 ms attention / 399.223 ms all GPU kernels.

## Tested experimental patch

The diff passes git apply --check, reproduces the exact tested candidate, and reverses to the original source in an isolated tree. Candidate syntax passes. No new GPU test was run.
