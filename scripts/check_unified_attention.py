"""Check vLLM's unmodified FP16 2D causal GQA path against explicit FP32 math.

This is a scoped correctness check, not a performance benchmark or race detector.
"""

import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import shutil
import sys
import traceback
from datetime import datetime, timezone

import torch
import triton
import vllm
from vllm.v1.attention.ops import triton_unified_attention as attention


H_Q, H_KV, D, BLOCK = 14, 2, 64, 16
ATOL, RTOL, REPEATS = 2e-3, 1e-2, 3
CASES = [
    [(2, 0)], [(3, 0)], [(17, 0)], [(33, 0)],
    [(951, 0)], [(964, 0)], [(33, 47)], [(3, 5), (17, 19)],
]


@torch.inference_mode()
def check_case(spec, seed):
    torch.manual_seed(seed)
    q_lens = [q for q, prefix in spec]
    kv_lens = [q + prefix for q, prefix in spec]
    pages = [(n + BLOCK - 1) // BLOCK for n in kv_lens]
    # Preserve the extra token stride of a Q view split from a QKV projection.
    qkv = torch.randn(sum(q_lens), (H_Q + 2 * H_KV) * D,
                      device="cuda", dtype=torch.float16)
    q = qkv[:, :H_Q * D].view(-1, H_Q, D)
    # Logical (blocks, heads, slots, K+V); K and V remain strided views.
    packed = torch.randn(sum(pages), H_KV, BLOCK, 2 * D,
                         device="cuda", dtype=torch.float16)
    k, v = packed.transpose(1, 2).split(D, dim=-1)
    permutation = torch.randperm(sum(pages)).tolist()
    table = torch.zeros(len(spec), max(pages), dtype=torch.int32)
    references = []
    q_start = page_start = 0
    for i, (qlen, prefix) in enumerate(spec):
        kvlen = qlen + prefix
        ids = permutation[page_start:page_start + pages[i]]
        table[i, :pages[i]] = torch.tensor(ids, dtype=torch.int32)
        page_start += pages[i]
        kd = torch.randn(kvlen, H_KV, D, device="cuda", dtype=torch.float16)
        vd = torch.randn_like(kd)
        pos = torch.arange(kvlen, device="cuda")
        physical = torch.tensor(ids, device="cuda")[pos // BLOCK]
        k[physical, pos % BLOCK] = kd
        v[physical, pos % BLOCK] = vd
        # Independent dense reference: use original K/V, not cache gathering.
        qf = q[q_start:q_start + qlen].float().transpose(0, 1)
        kf = kd.float().repeat_interleave(H_Q // H_KV, dim=1).transpose(0, 1)
        vf = vd.float().repeat_interleave(H_Q // H_KV, dim=1).transpose(0, 1)
        scores = torch.matmul(qf, kf.transpose(-1, -2)) / math.sqrt(D)
        causal = pos[None, :] <= prefix + torch.arange(qlen, device="cuda")[:, None]
        scores.masked_fill_(~causal[None, :, :], float("-inf"))
        references.append(torch.matmul(scores.softmax(-1), vf).transpose(0, 1))
        q_start += qlen
    reference = torch.cat(references, dim=0)
    starts = [0]
    for qlen in q_lens:
        starts.append(starts[-1] + qlen)
    out = torch.empty(sum(q_lens), H_Q, D, device="cuda", dtype=torch.float16)
    kwargs = dict(
        q=q, k=k, v=v, out=out,
        cu_seqlens_q=torch.tensor(starts, device="cuda", dtype=torch.int32),
        max_seqlen_q=max(q_lens),
        seqused_k=torch.tensor(kv_lens, device="cuda", dtype=torch.int32),
        max_seqlen_k=max(kv_lens), softmax_scale=1 / math.sqrt(D),
        causal=True, window_size=(-1, -1), block_table=table.to("cuda"),
        softcap=0.0, q_descale=None, k_descale=None, v_descale=None,
    )
    inspect.signature(attention.unified_attention).bind(**kwargs)
    worst_abs = worst_scaled = 0.0
    passed = True
    for _ in range(REPEATS):
        out.fill_(float("nan"))
        attention.unified_attention(**kwargs)
        torch.cuda.synchronize()
        difference = (out.float() - reference).abs()
        finite = bool(torch.isfinite(out).all().item())
        absolute = difference.max().item() if finite else float("inf")
        scaled = (difference / (ATOL + RTOL * reference.abs())).max().item() if finite else float("inf")
        worst_abs = max(worst_abs, absolute)
        worst_scaled = max(worst_scaled, scaled)
        passed = passed and finite and scaled <= 1.0
    return dict(spec=spec, seed=seed, q_stride=list(q.stride()),
                k_stride=list(k.stride()), v_stride=list(v.stride()),
                max_abs_error=worst_abs, max_scaled_error=worst_scaled, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if not args.output_root.is_dir():
        raise RuntimeError(f"Output root must already exist: {args.output_root}")
    run = args.output_root / datetime.now(timezone.utc).strftime("attention_correctness_%Y%m%d_%H%M%S_%f_utc")
    run.mkdir()
    shutil.copy2(__file__, run / Path(__file__).name)
    source = Path(attention.__file__)
    shutil.copy2(source, run / source.name)
    report = dict(status="RUNNING", torch=torch.__version__, triton=triton.__version__,
                  vllm=vllm.__version__, python=sys.version, cuda=torch.version.cuda,
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  signature=str(inspect.signature(attention.unified_attention)),
                  atol=ATOL, rtol=RTOL, repeats=REPEATS, cases=[])
    try:
        assert vllm.__version__ == "0.32.0", "Expected vLLM 0.32.0"
        assert torch.cuda.is_available(), "CUDA unavailable"
        report.update(gpu=torch.cuda.get_device_name(0),
                      capability=torch.cuda.get_device_capability(0))
        torch.backends.cuda.matmul.allow_tf32 = False
        saved = Path("/content/attention_baseline") / source.name
        if saved.is_file() and saved.read_bytes() != source.read_bytes():
            raise RuntimeError("Installed source differs from saved baseline; refusing baseline label")
        print("=== Unmodified vLLM vs FP32 reference ===", flush=True)
        print(f"atol={ATOL}, rtol={RTOL}, repeats={REPEATS}", flush=True)
        for i, spec in enumerate(CASES):
            row = check_case(spec, 20261030 + i)
            report["cases"].append(row)
            print(f"spec={spec} max_abs={row['max_abs_error']:.6g} "
                  f"scaled_error={row['max_scaled_error']:.4f} "
                  f"{'PASS' if row['passed'] else 'FAIL'}", flush=True)
        assert all(row["passed"] for row in report["cases"]), "Numerical check failed; do not tune yet"
        report["status"] = "PASS"
    except Exception:
        report["status"] = "FAIL"
        report["error"] = traceback.format_exc()
        raise
    finally:
        # JSON null for nonfinite errors; preserve strict JSON for later tools.
        for row in report["cases"]:
            for key in ("max_abs_error", "max_scaled_error"):
                if not math.isfinite(row[key]):
                    row[key] = None
        result = run / "report.json"
        result.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        digest = hashlib.sha256(result.read_bytes()).hexdigest()
        (run / "report.sha256").write_text(f"{digest}  report.json\n", encoding="utf-8")
        print("status:", report["status"], flush=True)
        print("saved:", run, flush=True)


if __name__ == "__main__":
    main()
