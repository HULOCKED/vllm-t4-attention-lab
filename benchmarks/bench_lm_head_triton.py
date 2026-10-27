import statistics

import torch
import triton
import triton.language as tl


K = 896
N = 151936
DTYPE = torch.float16


@triton.jit
def lm_head_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    M,
    N,
    K,
    sxm,
    sxk,
    swk,
    swn,
    sym,
    syn,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        k_mask = k < K

        x_value = tl.load(
            x_ptr + pid_m * sxm + k * sxk,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)
        w_value = tl.load(
            w_ptr + k[:, None] * swk + n[None, :] * swn,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(x_value[:, None] * w_value, axis=0)

    tl.store(
        y_ptr + pid_m * sym + n * syn,
        acc.to(tl.float16),
        mask=n_mask,
    )


def triton_lm_head(x, weight, block_n):
    y = torch.empty(
        (x.shape[0], weight.shape[1]),
        device=x.device,
        dtype=x.dtype,
    )
    num_pid_n = triton.cdiv(weight.shape[1], block_n)
    grid = (x.shape[0] * num_pid_n,)

    lm_head_kernel[grid](
        x,
        weight,
        y,
        x.shape[0],
        weight.shape[1],
        weight.shape[0],
        x.stride(0),
        x.stride(1),
        weight.stride(0),
        weight.stride(1),
        y.stride(0),
        y.stride(1),
        BLOCK_K=128,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return y


def bench(fn, warmup=10, trials=30, repeats=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    values = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(trials):
            fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000.0 / trials)
    return statistics.median(values)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    # Start with the decode case. BLOCK_N=1 launches one program per
    # vocabulary entry, so larger row counts are intentionally left for a
    # later, separately tuned run.
    for rows in (1,):
        # [N, K] contiguous -> [K, N] transpose with stride [1, K].
        weight = torch.randn(N, K, device="cuda", dtype=DTYPE).t()
        x = torch.randn(rows, K, device="cuda", dtype=DTYPE)
        reference = torch.mm(x, weight)

        print(f"rows={rows}, weight_stride={tuple(weight.stride())}")
        print({"torch_mm_us": round(bench(lambda: torch.mm(x, weight)), 3)})

        for block_n in (1, 4, 8):
            output = triton_lm_head(x, weight, block_n)
            torch.cuda.synchronize()
            error = (output - reference).abs().max().item()
            latency = bench(lambda: triton_lm_head(x, weight, block_n))
            print({
                "block_n": block_n,
                "triton_us": round(latency, 3),
                "max_abs_error": error,
            })


if __name__ == "__main__":
    main()
