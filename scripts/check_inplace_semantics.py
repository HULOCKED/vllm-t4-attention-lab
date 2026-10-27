"""Check the local in-place fused residual + RMSNorm contract."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernels.rmsnorm_triton import fused_add_rms_norm_inplace


def run(dtype: torch.dtype, rows: int, n_cols: int) -> tuple[float, float]:
    torch.manual_seed(rows + n_cols)
    x = torch.randn((rows, n_cols), device="cuda", dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.randn((n_cols,), device="cuda", dtype=dtype)
    x_old = x.clone()
    residual_old = residual.clone()

    hidden = x_old + residual_old
    expected_x = torch.nn.functional.rms_norm(
        hidden, (n_cols,), weight=weight, eps=1e-6
    )
    expected_residual = hidden
    fused_add_rms_norm_inplace(x, residual, weight, 1e-6)
    torch.cuda.synchronize()

    x_error = (x - expected_x).abs().max().item()
    residual_error = (residual - expected_residual).abs().max().item()
    return x_error, residual_error


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    for dtype in (torch.float16, torch.bfloat16):
        for rows, n_cols in ((1, 3072), (8, 4096), (128, 6144)):
            x_error, residual_error = run(dtype, rows, n_cols)
            print(
                f"dtype={dtype} shape=({rows}, {n_cols}) "
                f"x_max_abs={x_error:.6g} residual_max_abs={residual_error:.6g}"
            )


if __name__ == "__main__":
    main()
