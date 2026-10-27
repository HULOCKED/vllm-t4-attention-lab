"""Compare eager, torch.compile, and the hand-written Triton RMSNorm kernel."""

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

from kernels.rmsnorm_triton import fused_add_rms_norm


def eager_reference(x, residual, weight):
    return torch.nn.functional.rms_norm(
        x + residual, (x.shape[1],), weight=weight, eps=1e-6
    )


def measure(fn, warmup: int, iterations: int, trials: int) -> list[float]:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(0)
    x = torch.randn((args.rows, args.hidden_size), device="cuda", dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.randn((args.hidden_size,), device="cuda", dtype=dtype)

    compiled = torch.compile(eager_reference, mode="reduce-overhead", fullgraph=True)
    # The first call includes graph capture and compilation and is excluded.
    compiled_output = compiled(x, residual, weight)
    torch.cuda.synchronize()
    eager_output = eager_reference(x, residual, weight)
    triton_output = fused_add_rms_norm(x, residual, weight, 1e-6)
    torch.cuda.synchronize()

    compiled_error = (compiled_output - eager_output).abs().max().item()
    triton_error = (triton_output - eager_output).abs().max().item()
    eager_samples = measure(
        lambda: eager_reference(x, residual, weight),
        args.warmup,
        args.iterations,
        args.trials,
    )
    compiled_samples = measure(
        lambda: compiled(x, residual, weight),
        args.warmup,
        args.iterations,
        args.trials,
    )
    triton_samples = measure(
        lambda: fused_add_rms_norm(x, residual, weight, 1e-6),
        args.warmup,
        args.iterations,
        args.trials,
    )

    result = {
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "cuda_runtime": torch.version.cuda,
        "dtype": args.dtype,
        "rows": args.rows,
        "hidden_size": args.hidden_size,
        "compiled_max_abs_error": compiled_error,
        "triton_max_abs_error": triton_error,
        "eager_us": statistics.median(eager_samples),
        "compiled_us": statistics.median(compiled_samples),
        "triton_us": statistics.median(triton_samples),
        "eager_samples_us": eager_samples,
        "compiled_samples_us": compiled_samples,
        "triton_samples_us": triton_samples,
    }
    print(json.dumps(result, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
