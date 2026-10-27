# Cloud vLLM A/B runbook

The cloud run is the next gate for a real vLLM comparison. Do not report the
local eager or Inductor comparison as a vLLM result.

## GPU admission check

Run this before installing vLLM:

```bash
nvidia-smi
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("gpu:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))
PY
```

The NVIDIA vLLM path requires compute capability 7.5 or newer. A T4, L4,
A10, A100 or H100 is a suitable candidate; a P100 is below that requirement
and should be skipped for this experiment.

Free Colab GPU type and runtime limits are dynamic. Kaggle may provide a P100
or, when available, T4 GPUs and can queue sessions. Record the actual GPU and
driver from `nvidia-smi`; never identify a result only by the platform name.

See the [vLLM GPU installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/),
[Colab resource limits](https://research.google.com/colaboratory/faq.html), and
[Kaggle GPU documentation](https://www.kaggle.com/docs/efficient-gpu-usage).

## Environment rule

Use a fresh Linux environment for vLLM. Its compiled CUDA extensions are tied
to the CUDA and PyTorch stack used by the wheel. Do not reuse the local
`torch 2.7.1+cu118` venv for the cloud vLLM installation.

Follow the current vLLM GPU installation instructions for the selected wheel,
then run `vllm download-kernels` when the installation asks for it. Save:

```text
GPU model and capability
NVIDIA driver
Python version
PyTorch version and CUDA runtime
vLLM version and commit/wheel
transformers version
pip freeze / uv lock
```

## A/B command

After vLLM's compiled extension is importable, run from the repository root:

```bash
python benchmarks/bench_vllm_c_kernel.py \
  --dtype float16 \
  --rows 1,32,128,512 \
  --hidden-sizes 3072,4096,6144 \
  --output results/vllm_ab_fp16.json
```

Repeat for BF16 only when the selected GPU and vLLM build support it. Keep the
same shapes, warmup, trial count and output semantics. If the custom op cannot
be imported, preserve the complete error instead of silently falling back to
PyTorch eager.

The vLLM A/B result is still a kernel-level result. Only after it passes
correctness should the same build be used for the vLLM serving benchmark.
