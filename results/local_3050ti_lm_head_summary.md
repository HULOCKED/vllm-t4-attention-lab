# RTX 3050 Ti lm_head Triton microbenchmark

## Workload

- GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4 GiB
- dtype: `float16`
- decode shape: `M=1, K=896, N=151936`
- weight shape: `[896, 151936]`
- weight stride: `[1, 896]`, matching the vLLM trace
- accumulation: FP32, output cast to FP16

## Result

| Configuration | Median latency (us) | Max abs error |
|---|---:|---:|
| PyTorch/cuBLAS | 1456.978 | reference |
| Triton `block_n=1` | 3348.582 | 0.03125 |
| Triton `block_n=4` | 1460.667 | 0.03125 |
| Triton `block_n=8` | 1456.192 | 0.03125 |

## Interpretation

`block_n=1` launches one program per vocabulary entry and is about 2.30x slower. `block_n=4` and `block_n=8` are effectively tied with cuBLAS; the sub-1% difference is within normal run-to-run noise. The simple Triton kernel therefore does not meet the speedup gate and should not replace vLLM's mature GEMV/cuBLAS path.

The absolute error is consistent with FP16 output rounding, but a final correctness gate should also record relative error and top-1 agreement before using the kernel in a report.

Absolute latency here is specific to the RTX 3050 Ti. The T4 profile remains the end-to-end reference for the cloud deployment.
