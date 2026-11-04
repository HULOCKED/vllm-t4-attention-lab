# Performance investigation: scoped two-warp Triton Attention on T4

Local discussion draft only — not submitted. Before publishing, attach public
reproducible evidence links and review every statement and source change.

Follow-up: actual SM75 PTX for both variants contains FMA and no MMA. The same
minimal FP16 dot compiled for SM80 emits MMA (compile-only control, never run
on T4). This matches existing issue #60821. PRs #61015 and #55380 already cover
the warning and FlashInfer restoration respectively; do not duplicate those
changes. The scoped warp result mitigates the existing FMA path, not the loss
of Tensor Core lowering. The same-input CUDA FA2 comparison is now complete,
after fixing a standalone CUDA 13.0 SDK version and linker layout. An exact
runtime-symbol/SASS match confirms HMMA instructions in the executed CUDA
kernel's function. See the November 4 comparison below; FlashInfer is existing
work, not a new CUDA kernel contribution from this project.

## Observation

On a Tesla T4, profiling Qwen2.5-0.5B-Instruct prefill identified unified
Triton Attention as the dominant GPU kernel. The initial vLLM 0.32.0 result
was followed by kernel and full-serving validation on the official wheel for
commit `be09292f0904ae594c5eeca401a926baefb90be5`, with its own dependencies.
Changing only the scoped launch policy from four to two warps improved the
measured long-prefill workloads. The candidate leaves attention arithmetic,
BLOCK_M/BLOCK_Q, masking, tile sizes and paged-cache addressing unchanged.

The tested scope is FP16, SM75, 14 query heads, two KV heads, head size 64,
single-sequence ordinary causal attention, with feature exclusions and
fallbacks. The serving benchmark used no-prefix inputs. Subsequent isolated
GPU tests covered eleven nonzero-prefix fixtures; arbitrary prefix lengths
and full chunked-prefill scheduling have not been established.

## Evidence

Warm, serial, non-streaming HTTP round-trip latency, one generated token.
English, Chinese and code inputs; 12 fixed token-ID cases; four repeats per
case per phase; 144 timed requests in an A/B/A sequence. Baseline below is the
mean of the A1 and A2 medians, not their pooled median.

| Input tokens | Baseline ms | Candidate ms | Speedup | Latency reduction |
|---:|---:|---:|---:|---:|
| 128 | 33.966 | 33.060 | 1.027x | No stable benefit |
| 512 | 46.650 | 39.943 | 1.168x | 14.4% |
| 964 | 109.687 | 84.755 | 1.294x | 22.7% |
| 2001 | 350.430 | 249.799 | 1.403x | 28.7% |

Eight GPU preflight cases passed FP32-reference numerical checks and expected
launch/fallback checks. Actual serving traces contained 24 Attention calls per
phase, with 128/64/128 threads per block. Profiling stopped before timing and
was followed by another warmup. Generated token IDs and selected-token
logprobs matched, including a 16-token decode smoke test. This is not a
full-vocabulary logits comparison. Installed source was restored afterward.

The per-block allocated register count decreased from 27648 to 15360;
static blocks/SM increased from two to four. Estimated warp occupancy remained
25%. These are static resource observations, not Nsight hardware-counter
measurements or proof of the causal mechanism.

Serving evidence archive SHA256:
`8c32f3473cfec526f1b06a8e4034ff397fb9d6217cc1a865a4aef6666107ab84`.
Local report: `results/t4_attention_upstream_e2e_20261103_summary.md`.
Runtime: torch 2.14.0+cu130, Triton 3.8.0,
vLLM 0.33.0rc1.dev477+gbe09292f0; all 199 dependency versions captured.
Model revision: `7ae557604adf67be50417f59c2c2f167def9a775`.

In the same wheel environment, 28 synthetic inputs passed 56 variant checks
and 392 interleaved CUDA Graph timing samples. Matched kernel speedups ranged
from 1.36x to 1.79x, including eleven nonzero-prefix fixtures. Fallbacks kept
four warps. Kernel evidence SHA256:
`ec2f78167c34c5d6a3c4aaa74107786171046101fa6b846ce98b9062625b3a52`.
The exact tested patch is `patches/vllm_be09292f0_sm75_attention_warps2.patch`.

No timed-region JIT/error events were found by access-log order. During owned
SIGTERM abort teardown, B and restored A2 logged EngineDeadError after all
74 responses and the shutdown trigger; these events are retained in the
evidence. No all-log-error-free or long-running stability claim is made.

## Same-input CUDA comparison and native engine follow-up

On the same pinned wheel, existing FlashInfer FA2 passed 84 variant checks and
588 interleaved graph-time samples over 28 inputs. Inputs, FP16 reference
standard, paged layout and random block table were shared with Triton. At
q964/prefix0/page16, the baseline/CUDA paired kernel ratio was about 28.6x.
Planning and compilation were excluded from graph timings. This is not an
HTTP or throughput ratio, and it is not attributed solely to instruction choice.

A separate native `LLM.generate` A/B/A with 144 timed requests observed
34.3%/58.9%/75.0% lower median wall time at 512/964/2001 input tokens, concurrency
one and one output token. Baseline drift was 3.9%–5.4% for these lengths.
q128 drift was 14.1%, exceeding the predefined 10% band; no stable q128 gain
is claimed. Token IDs matched and maximum selected-token logprob error was
0.002444, below 0.01. This is not a full-vocabulary logits comparison.

The native experiment temporarily admitted SM75 in the fixed FlashInfer
backend for this head-size-64 model, following existing PR #55380's direction;
the installed source was restored exactly. It is not a general SM75 support
claim or a duplicate restoration proposal. The sampler setting was held
constant. No timed-region JIT warning or ERROR appeared in the native logs.

For a real q964 FA2 invocation, the unique profiled GPU symbol exactly matches
a function in its SM75 binary containing 272 static HMMA instructions. The
binary, raw/demangled SASS and trace are archived. Static counts are not dynamic
instruction counts or Tensor Core utilization counters.

Local report: `results/t4_attention_flashinfer_20261104_summary.md`.
Evidence SHA256 values:

- CUDA boundary matrix: `fc2fa572e41981f45cab722de1dacd0ec4195830619205400efd24118805c6a1`.
- Native engine: `95cc621aff713f58f7ac8a3ca3779fe2b91f667bee5bef4e37bb1ad595d78e76`.
- Exact-symbol SASS: `85098a8b5e2ff1e5e693ebfa436fdb5dbf8df0f4db16297cee35a6e0b02b57db`.

## Questions for maintainers

Would a narrow SM75 launch-policy tuning be useful upstream, or should this
remain an external tuning result until a broader configuration study exists?
If useful, which existing policy/configuration mechanism should own the
selection? The current experimental query-length bounds and model-specific
head configuration are not proposed as universal tuning rules.

Before a code PR, I would resolve the short-input crossover and accepted
selection mechanism, then extend the relevant upstream regression coverage.
The official commit wheel now has kernel and serving evidence; this was not a
source build or the full upstream test suite. The isolated-file experiment
using old wheel dependencies remains a separate historical result.
The fixtures exercise the 2D path; split-K/3D and real chunked-prefill
scheduling remain uncovered. No cross-GPU, BF16, quantization, streaming TTFT,
full-vocabulary logits, concurrent throughput or statistical-significance
claim is made. This is not a controlled independent-session replication.

## AI assistance

AI tools assisted with experimental scripts, analysis, the patch and this
draft. Human review, understanding of every changed line, relevant validation
and the project's contribution requirements must be completed before submission.
