"""Triton implementation of a functional fused residual add + RMSNorm."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_add_rms_norm_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    y_ptr,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    offsets = tl.max_contiguous(tl.multiple_of(offsets, 8), 8)
    mask = offsets < n_cols

    x = tl.load(x_ptr + row * n_cols + offsets, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(
        residual_ptr + row * n_cols + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    hidden = x + residual
    mean_square = tl.sum(hidden * hidden, axis=0) / n_cols
    normalized = hidden * tl.rsqrt(mean_square + eps)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    y = normalized * weight
    tl.store(y_ptr + row * n_cols + offsets, y, mask=mask)


def fused_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_warps: int | None = None,
) -> torch.Tensor:
    """Compute ``RMSNorm(x + residual)`` with one Triton kernel.

    This first version is functional: it returns a new output and does not
    mutate ``x`` or ``residual``. The in-place semantics used by a serving
    framework will be considered only after this version has a baseline.
    """
    if x.ndim != 2 or residual.shape != x.shape:
        raise ValueError("x and residual must have the same 2D shape")
    if weight.ndim != 1 or weight.shape[0] != x.shape[1]:
        raise ValueError("weight must have one element per hidden dimension")
    if x.device.type != "cuda" or residual.device != x.device or weight.device != x.device:
        raise ValueError("all tensors must be on the same CUDA device")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("the initial kernel supports float16 and bfloat16 inputs")

    rows, n_cols = x.shape
    y = torch.empty_like(x)
    block_size = triton.next_power_of_2(n_cols)
    selected_warps = num_warps or (4 if n_cols <= 2048 else 8)
    _fused_add_rms_norm_kernel[(rows,)](
        x,
        residual,
        weight,
        y,
        n_cols,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=selected_warps,
    )
    return y


@triton.jit
def _fused_add_rms_norm_inplace_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    offsets = tl.max_contiguous(tl.multiple_of(offsets, 8), 8)
    mask = offsets < n_cols

    x = tl.load(x_ptr + row * n_cols + offsets, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(
        residual_ptr + row * n_cols + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    hidden = x + residual
    mean_square = tl.sum(hidden * hidden, axis=0) / n_cols
    normalized = hidden * tl.rsqrt(mean_square + eps)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    y = normalized * weight
    tl.store(residual_ptr + row * n_cols + offsets, hidden, mask=mask)
    tl.store(x_ptr + row * n_cols + offsets, y, mask=mask)


def fused_add_rms_norm_inplace(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_warps: int | None = None,
) -> None:
    """Apply the local in-place contract used by the semantic test.

    On return, ``residual`` contains ``x_old + residual_old`` and ``x``
    contains the RMSNorm output of that sum. This contract is intentionally
    kept separate from the functional API until it is matched to vLLM's
    actual custom-op semantics.
    """
    if x.ndim != 2 or residual.shape != x.shape:
        raise ValueError("x and residual must have the same 2D shape")
    if weight.ndim != 1 or weight.shape[0] != x.shape[1]:
        raise ValueError("weight must have one element per hidden dimension")
    if x.device.type != "cuda" or residual.device != x.device or weight.device != x.device:
        raise ValueError("all tensors must be on the same CUDA device")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("the initial kernel supports float16 and bfloat16 inputs")

    rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    selected_warps = num_warps or (4 if n_cols <= 2048 else 8)
    _fused_add_rms_norm_inplace_kernel[(rows,)](
        x,
        residual,
        weight,
        n_cols,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=selected_warps,
    )
