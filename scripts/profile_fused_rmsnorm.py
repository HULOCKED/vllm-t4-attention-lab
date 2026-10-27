"""Collect a small PyTorch profiler trace for the RMSNorm comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernels.rmsnorm_triton import fused_add_rms_norm


def reference(x, residual, weight):
    return torch.nn.functional.rms_norm(
        x + residual, (x.shape[1],), weight=weight, eps=1e-6
    )


def collect(label, fn, output_path: Path) -> None:
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            fn()
        torch.cuda.synchronize()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(output_path))
    print(f"[{label}] trace={output_path}")
    print(
        prof.key_averages()
        .table(sort_by="self_cuda_time_total", row_limit=12)
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.manual_seed(0)
    x = torch.randn((128, 4096), device="cuda", dtype=torch.float16)
    residual = torch.randn_like(x)
    weight = torch.randn((4096,), device="cuda", dtype=torch.float16)

    collect(
        "reference",
        lambda: reference(x, residual, weight),
        REPO_ROOT / "results" / "profile_reference.json",
    )
    collect(
        "triton",
        lambda: fused_add_rms_norm(x, residual, weight, 1e-6),
        REPO_ROOT / "results" / "profile_triton.json",
    )


if __name__ == "__main__":
    main()
