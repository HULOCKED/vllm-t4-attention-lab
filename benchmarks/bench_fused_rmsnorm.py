"""Correctness and device-time benchmark for fused residual add + RMSNorm."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernels.rmsnorm_triton import fused_add_rms_norm


EPS = 1e-6
DEFAULT_SHAPES = ((1, 4096), (8, 4096), (32, 4096), (128, 4096), (512, 4096))


def reference(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.rms_norm(
        x + residual, (x.shape[1],), weight=weight, eps=EPS
    )


def measure_device_us(fn, warmup: int, iterations: int, trials: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / iterations)
    return samples


def benchmark_shape(
    rows: int,
    n_cols: int,
    dtype: torch.dtype,
    warmup: int,
    iterations: int,
    trials: int,
):
    x = torch.randn((rows, n_cols), device="cuda", dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.randn((n_cols,), device="cuda", dtype=torch.float16)

    reference_output = reference(x, residual, weight)
    triton_output = fused_add_rms_norm(x, residual, weight, EPS)
    torch.cuda.synchronize()
    abs_error = (triton_output - reference_output).abs()
    max_abs_error = abs_error.max().item()
    p99_abs_error = torch.quantile(abs_error.float().flatten(), 0.99).item()

    reference_samples = measure_device_us(
        lambda: reference(x, residual, weight), warmup, iterations, trials
    )
    triton_samples = measure_device_us(
        lambda: fused_add_rms_norm(x, residual, weight, EPS),
        warmup,
        iterations,
        trials,
    )
    reference_us = statistics.median(reference_samples)
    triton_us = statistics.median(triton_samples)
    return {
        "rows": rows,
        "hidden_size": n_cols,
        "dtype": str(x.dtype).replace("torch.", ""),
        "max_abs_error": max_abs_error,
        "p99_abs_error": p99_abs_error,
        "reference_us": reference_us,
        "triton_us": triton_us,
        "speedup": reference_us / triton_us,
        "reference_samples_us": reference_samples,
        "triton_samples_us": triton_samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--hidden-sizes", default="4096")
    parser.add_argument("--rows", default="1,8,32,128,512")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    dtype = getattr(torch, args.dtype)
    hidden_sizes = [int(value) for value in args.hidden_sizes.split(",")]
    rows_list = [int(value) for value in args.rows.split(",")]
    shapes = [(rows, hidden_size) for hidden_size in hidden_sizes for rows in rows_list]
    torch.manual_seed(0)
    results = [
        benchmark_shape(rows, n_cols, dtype, args.warmup, args.iterations, args.trials)
        for rows, n_cols in shapes
    ]
    report = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "cuda_runtime": torch.version.cuda,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "trials": args.trials,
        "shapes": shapes,
        "results": results,
    }

    print("shape       ref_us   triton_us  speedup  max_abs_error")
    for item in results:
        shape = f"({item['rows']}, {item['hidden_size']})"
        print(
            f"{shape:13} {item['reference_us']:8.2f} "
            f"{item['triton_us']:10.2f} {item['speedup']:7.3f} "
            f"{item['max_abs_error']:.6g}"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
