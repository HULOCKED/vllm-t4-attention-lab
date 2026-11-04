# T4 attention warps=2 end-to-end A/B/A — 2026-10-30

## Result and scope

The locally rechecked run passed output checks and measured lower warm HTTP
latency for a scoped warps=2 attention launch inside vLLM. At 2001 input
tokens, the mean of the two baseline medians was 327.932 ms versus
235.226 ms for the candidate: 1.394x speedup, or 28.27% less latency.

These are sequential, non-streaming HTTP requests generating one token,
with pretokenized input, concurrency 1, and prefix caching disabled.
They are not streaming TTFT, decode throughput, or concurrent service
capacity measurements. Startup/model loading/JIT warmup are excluded.

## Environment and implementation

- Tesla T4, SM75; vLLM 0.32.0; PyTorch 2.13.0+cu130; Triton 3.7.1.
- Qwen/Qwen2.5-0.5B-Instruct, FP16, max model length 2048.
- TRITON_ATTN; block size 16; max_num_seqs 8;
  max_num_batched_tokens 2048; gpu_memory_utilization 0.8.
- Only `launch_num_warps` changes to 2 when the experiment guard matches.
  BLOCK_M, BLOCK_Q, tile selection and attention arithmetic are unchanged.
- Guard: SM75 CUDA, FP16 Q/K/V/output, 14 Q heads, 2 KV heads, head size 64,
  single sequence, query length 128–2001, page size 16/32, causal 2D prefill,
  unquantized KV and no optional bias/window/sink/TD features.
- Other cases, including one-token decode, retain the original launch policy.
- The script pins one resolved Hugging Face model revision for every phase.
  Revision: `7ae557604adf67be50417f59c2c2f167def9a775`.
  Exact token IDs are frozen in the archived `workload.json`.

Entry point: `benchmarks/bench_attention_e2e.py`. Its guard CPU self-test
passed 1 accepted and 28 rejected examples before the server run.

## Measurement protocol

1. A1: original source, fresh server.
2. B: guarded candidate source, fresh server.
3. A2: restored original source, fresh server.

All phases use the same frozen token IDs and the same shuffled request order.
Each phase warms every length twice, then runs a 16-token decode smoke check.
Eight measured rounds produce 8 samples per length, 32 per phase, 96 total.
The timer surrounds a blocking `requests.Session.post` through complete
response-body receipt. Client serialization, transport and response transfer
are included; subsequent JSON parsing is outside the timed region.
`logprobs=1` and output token IDs are requested in all phases.

The speedup below uses `((median(A1) + median(A2)) / 2) / median(B)`.
The two baseline distributions are not pooled. The 10% baseline-drift band
was set in the script before this run; passing it is a stability check, not
a statistical significance test. Raw samples have now been independently
recomputed from the locally imported archive.

| Input tokens | A1 median ms | B median ms | A2 median ms | Mean baseline medians ms | Speedup | Latency reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 29.439 | 28.350 | 29.652 | 29.5455 | 1.042x | 4.05% |
| 512 | 42.864 | 36.466 | 43.865 | 43.3645 | 1.189x | 15.91% |
| 964 | 101.364 | 79.913 | 102.155 | 101.7595 | 1.273x | 21.47% |
| 2001 | 325.905 | 235.226 | 329.959 | 327.9320 | 1.394x | 28.27% |

Reported A2/A1 ratios: 1.007, 1.023, 1.008, 1.012. All are within the
predefined 10% band. The small q128 effect needs particular caution given
only 8 samples in each phase and the lack of an independent repeat.

## Correctness and actual-path evidence

- Generated token IDs match A1 for B and A2, for every measured request and
  the 16-token decode smoke check.
- Maximum selected-token logprob absolute difference is 0.0, against a
  predeclared 0.01 tolerance. This does not compare full-vocabulary logits.
- Independent single-operator FP32 reference validation was completed first
  on 23 synthetic fixtures; see the extended-validation report.
- B's engine log explicitly records activation at query lengths
  128/512/964/2001. Baseline logs did not activate the candidate.
- Actual Q stride: (896, 64, 1). K/V stride: (4096, 256, 128, 1), page 16.
  This matches the contiguous-Q / BNHD layout family included in the earlier
  synthetic validation, rather than relying on a BHND-only benchmark.
- The run reported `source restored: True` and successful backup SHA256
  verification. The experiment terminates its own server processes.

## Evidence and remaining work

The local audit verified all 50 archive files and 28 nested manifest entries,
recomputed all 96 timed request observations, and matched the local scripts
against the executed snapshots byte for byte. It also rechecked token IDs
and selected logprobs for warmup requests, timed requests and decode smoke.

Each phase has 41 successful POST responses. Its one JIT warning occurs
before the first completion response, within warmup; none occurs in the
timed-request region by access-log ordering. No ERROR/Traceback events were
found in those timed regions. This log-order check does not provide absolute
per-request compiler timestamps.

At q128, A1/B/A2 sample ranges overlap substantially. At q512/q964/q2001,
every observed B sample is below every A1/A2 sample. No samples were dropped.
These are descriptive properties of this run, not independent repetitions.

The canonical ZIP, [audit](artifacts/attention_20261030/audit.md), JSON and
96-row CSV are in `results/artifacts/attention_20261030/`. A Drive copy remains:

```text
MyDrive/vllm_project_backup/attention_e2e_aba_20261030_050607_961611_utc
```

An exact diff of the tested candidate is in `patches/`, with an isolated
apply/reverse check. Next: review the experiment instrumentation, adapt the
patch to an intended upstream branch, independently repeat the measurements
and add relevant regression coverage. No upstream PR has been opened.
The current evidence does not establish gains on other GPUs, BF16,
quantization, larger batches, or concurrent/long-output serving workloads.
