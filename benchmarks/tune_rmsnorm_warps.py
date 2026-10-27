"""Sweep Triton num_warps for the functional fused RMSNorm kernel."""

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


def measure(
    x0,
    residual0,
    weight,
    num_warps: int,
    warmup: int,
    trials: int,
) -> list[float]:
    x = torch.empty_like(x0)
    residual = torch.empty_like(residual0)
    for _ in range(warmup):
        x.copy_(x0)
        residual.copy_(residual0)
        fused_add_rms_norm_inplace(
            x, residual, weight, 1e-6, num_warps=num_warps
        )
    torch.cuda.synchronize()
    samples = []
    for _ in range(trials):
        x.copy_(x0)
        residual.copy_(residual0)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fused_add_rms_norm_inplace(
            x, residual, weight, 1e-6, num_warps=num_warps
        )
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--rows", default="1,32,128,512")
    parser.add_argument("--hidden-sizes", default="3072,4096,6144")
    parser.add_argument("--warps", default="2,4,8")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    dtype = getattr(torch, args.dtype)
    rows_list = [int(value) for value in args.rows.split(",")]
    hidden_sizes = [int(value) for value in args.hidden_sizes.split(",")]
    warps_list = [int(value) for value in args.warps.split(",")]
    torch.manual_seed(0)
    results = []

    for n_cols in hidden_sizes:
        for rows in rows_list:
            x = torch.randn((rows, n_cols), device="cuda", dtype=dtype)
            residual = torch.randn_like(x)
            weight = torch.randn((n_cols,), device="cuda", dtype=dtype)
            for warps in warps_list:
                samples = measure(
                    x, residual, weight, warps, args.warmup, args.trials
                )
                results.append(
                    {
                        "rows": rows,
                        "hidden_size": n_cols,
                        "dtype": args.dtype,
                        "num_warps": warps,
                        "median_us": statistics.median(samples),
                        "samples_us": samples,
                    }
                )

    report = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "cuda_runtime": torch.version.cuda,
        "results": results,
    }
    print("shape       warps  median_us")
    for item in results:
        print(
            f"({item['rows']}, {item['hidden_size']}) "
            f"{item['num_warps']:5d} {item['median_us']:10.2f}"
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
