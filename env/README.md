# Local kernel environment

The verified local environment is:

```text
OS:          Windows 11 + WSL2
Distro:      Ubuntu 24.04.5 LTS
Python:      3.12.3
GPU:         NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4096 MiB
Driver:      546.92
PyTorch:     2.7.1+cu118
Triton:      3.3.1
NumPy:       2.2.6
GCC:         13.3.0
```

The venv is kept in the Linux filesystem at `/home/yhoohyoo/venvs/vllm-cuda`; source code remains in the Windows workspace and is accessed from WSL through `/mnt/d/...`.

The first validation command is:

```bash
~/venvs/vllm-cuda/bin/python scripts/smoke_triton.py
```

This checks CUDA visibility, Triton JIT compilation, and RMSNorm numerical agreement. It is an environment smoke test, not a performance result.
