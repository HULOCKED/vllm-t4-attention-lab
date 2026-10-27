"""Compare the local Triton kernel with vLLM's CUDA custom op.

This script intentionally fails with an actionable message when vLLM's
compiled extension is not installed. It is meant to run in the compatible
Linux/cloud environment rather than silently falling back to PyTorch eager.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernels.rmsnorm_triton import fused_add_rms_norm_inplace

EPS = 1e-6


def load_vllm_op():
    try:
        import vllm._custom_ops  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on external install
        raise RuntimeError(
            "vLLM compiled CUDA extensions are unavailable. Install a "
            "vLLM build compatible with this PyTorch/CUDA environment first."
        ) from exc
    if not hasattr(torch.ops, "_C") or not hasattr(torch.ops._C, "fused_add_rms_norm"):
        raise RuntimeError("torch.ops._C.fused_add_rms_norm was not registered")
    return torch.ops._C.fused_add_rms_norm


def measure_inplace(op, x0, residual0, weight, warmup, trials, op_kwargs=None):
    op_kwargs = op_kwargs or {}
    x = torch.empty_like(x0)
    residual = torch.empty_like(residual0)
    for _ in range(warmup):
        x.copy_(x0)
        residual.copy_(residual0)
        op(x, residual, weight, EPS, **op_kwargs)
    torch.cuda.synchronize()

    samples = []
    for _ in range(trials):
        x.copy_(x0)
        residual.copy_(residual0)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        op(x, residual, weight, EPS, **op_kwargs)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--rows", default="1,32,128,512")
    parser.add_argument("--hidden-sizes", default="3072,4096,6144")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--triton-warps", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    vllm_op = load_vllm_op()
    dtype = getattr(torch, args.dtype)
    rows_list = [int(value) for value in args.rows.split(",")]
    hidden_sizes = [int(value) for value in args.hidden_sizes.split(",")]
    torch.manual_seed(0)

    results = []
    for n_cols in hidden_sizes:
        for rows in rows_list:
            x0 = torch.randn((rows, n_cols), device="cuda", dtype=dtype)
            residual0 = torch.randn_like(x0)
            weight = torch.randn((n_cols,), device="cuda", dtype=dtype)

            x_vllm = x0.clone()
            residual_vllm = residual0.clone()
            x_triton = x0.clone()
            residual_triton = residual0.clone()
            vllm_op(x_vllm, residual_vllm, weight, EPS)
            fused_add_rms_norm_inplace(
                x_triton,
                residual_triton,
                weight,
                EPS,
                num_warps=args.triton_warps,
            )
            torch.cuda.synchronize()
            x_error = (x_vllm - x_triton).abs().max().item()
            residual_error = (residual_vllm - residual_triton).abs().max().item()

            vllm_samples = measure_inplace(
                vllm_op, x0, residual0, weight, args.warmup, args.trials
            )
            triton_samples = measure_inplace(
                fused_add_rms_norm_inplace,
                x0,
                residual0,
                weight,
                args.warmup,
                args.trials,
                op_kwargs={"num_warps": args.triton_warps},
            )
            vllm_us = statistics.median(vllm_samples)
            triton_us = statistics.median(triton_samples)
            results.append(
                {
                    "rows": rows,
                    "hidden_size": n_cols,
                    "dtype": args.dtype,
                    "vllm_us": vllm_us,
                    "triton_us": triton_us,
                    "vllm_over_triton": vllm_us / triton_us,
                    "x_max_abs_error": x_error,
                    "residual_max_abs_error": residual_error,
                    "vllm_samples_us": vllm_samples,
                    "triton_samples_us": triton_samples,
                }
            )

    report = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "cuda_runtime": torch.version.cuda,
        "warmup": args.warmup,
        "trials": args.trials,
        "results": results,
    }
    print("shape       vllm_us  triton_us  vllm/triton  x_error  residual_error")
    for item in results:
        print(
            f"({item['rows']}, {item['hidden_size']}) "
            f"{item['vllm_us']:8.2f} {item['triton_us']:10.2f} "
            f"{item['vllm_over_triton']:11.3f} "
            f"{item['x_max_abs_error']:.6g} {item['residual_max_abs_error']:.6g}"
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
