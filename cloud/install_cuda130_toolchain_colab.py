# LIVE_CUDA130_TOOLCHAIN_20261103 -- complete independent Colab cell.
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import tempfile

python = Path('/content/vllm_upstream_be09292/.venv/bin/python')
target = Path('/content/cuda_toolchain_130')
pins = ['nvidia-cuda-nvcc==13.0.88', 'nvidia-cuda-crt==13.0.88',
        'nvidia-nvvm==13.0.88', 'nvidia-cuda-runtime==13.0.96',
        'nvidia-cuda-cccl==13.0.85']
assert python.is_file() and shutil.which('uv')
target.mkdir(exist_ok=True)
command = [shutil.which('uv'), 'pip', 'install', '--python', str(python),
           '--target', str(target), '--only-binary=:all:', *pins]
print('Standalone SDK only; the vLLM environment packages remain unchanged', flush=True)
proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, bufsize=1)
lines = []
for line in proc.stdout:
    lines.append(line)
    print(line, end='', flush=True)
assert proc.wait() == 0, 'Standalone CUDA 13.0 SDK installation failed'
sdk = target / 'nvidia/cu13'
nvcc = sdk / 'bin/nvcc'
assert nvcc.is_file() and (sdk / 'include/cuda_runtime.h').is_file()
text = subprocess.check_output([str(nvcc), '--version'], text=True)
assert 'release 13.0' in text and 'V13.0.88' in text
work = Path(tempfile.mkdtemp(prefix='cuda130_compile_probe_'))
source = work / 'probe.cu'
source.write_text('#include <cuda_runtime.h>\n#include <cooperative_groups.h>\n'
                  '#include <cuda_fp16.h>\nextern "C" __global__ void probe() {}\n')
result = subprocess.run([str(nvcc), '-cubin', '-arch=sm_75', str(source), '-o', str(work/'probe.cubin')],
                        text=True, capture_output=True)
print(result.stdout, result.stderr, flush=True)
report = dict(status='PASS' if result.returncode == 0 else 'FAIL', pins=pins,
              target=str(target), cuda_home=str(sdk), nvcc_version=text,
              compile_returncode=result.returncode, compile_stdout=result.stdout,
              compile_stderr=result.stderr, install_output=''.join(lines),
              sm75_cubin_sha256=(hashlib.sha256((work/'probe.cubin').read_bytes()).hexdigest()
                                  if result.returncode == 0 else None))
(target/'toolchain_report.json').write_text(json.dumps(report, indent=2))
assert result.returncode == 0, 'CUDA 13.0 compiler/header probe failed; inspect saved report'
print('CUDA130_TOOLCHAIN_READY', sdk, flush=True)
