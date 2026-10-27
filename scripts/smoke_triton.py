"""Minimal CUDA/Triton smoke test for the project environment."""

import torch
import triton
import triton.language as tl


@triton.jit
def rms_norm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_cols
    x = tl.load(x_ptr + row * n_cols + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(w_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    mean_square = tl.sum(x * x, axis=0) / n_cols
    y = x * tl.rsqrt(mean_square + eps) * weight
    tl.store(y_ptr + row * n_cols + offsets, y, mask=mask)


def triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    rows, n_cols = x.shape
    y = torch.empty_like(x)
    block_size = triton.next_power_of_2(n_cols)
    rms_norm_kernel[(rows,)](x, weight, y, n_cols, eps, BLOCK_SIZE=block_size)
    return y


def main() -> None:
    assert torch.cuda.is_available(), "CUDA is not available"
    print("torch:", torch.__version__)
    print("triton:", triton.__version__)
    print("device:", torch.cuda.get_device_name(0))

    torch.manual_seed(0)
    max_abs_error = 0.0
    for rows, n_cols in ((1, 128), (4, 4096), (17, 4096)):
        x = torch.randn((rows, n_cols), device="cuda", dtype=torch.float16)
        weight = torch.randn((n_cols,), device="cuda", dtype=torch.float16)
        reference = torch.nn.functional.rms_norm(
            x.float(), (n_cols,), weight=weight.float(), eps=1e-6
        ).half()
        actual = triton_rms_norm(x, weight, 1e-6)
        torch.cuda.synchronize()
        error = (actual - reference).abs().max().item()
        max_abs_error = max(max_abs_error, error)
        print(f"shape=({rows}, {n_cols}) max_abs_error={error:.6g}")

    assert max_abs_error < 2e-3, max_abs_error
    print("status: PASS")


if __name__ == "__main__":
    main()
