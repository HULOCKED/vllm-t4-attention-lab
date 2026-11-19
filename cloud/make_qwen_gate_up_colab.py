"""Bundle the T4 gate/up projection microbenchmark into one Colab script."""

import argparse
import base64
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = ('cloud/install_upstream_wheel_colab.py', 'benchmarks/bench_lm_head_traffic.py',
         'benchmarks/bench_lm_head_triton.py', 'benchmarks/bench_qwen_gate_up_swiglu.py',
         'results/artifacts/decode_lookup_20261118/lookup_workload.json')


def build(cuda_mma=False):
    bundle = {}
    paths = FILES
    if cuda_mma:
        paths += ('benchmarks/bench_qwen_gate_up_native.py', 'kernels/qwen_swiglu_mma.cu')
    for name in paths:
        data = (ROOT / name).read_bytes()
        bundle[name] = [base64.b64encode(data).decode(), hashlib.sha256(data).hexdigest()]
    benchmark = 'bench_qwen_gate_up_native.py' if cuda_mma else 'bench_qwen_gate_up_swiglu.py'
    flags = [] if cuda_mma else ['--selected-only']
    label = 'CUDA_MMA' if cuda_mma else 'TRITON'
    output_name = 'qwen_gate_up_mma_t4.json' if cuda_mma else 'qwen_gate_up_swiglu_t4.json'
    return f'''# VLLM_QWEN_GATE_UP_{label}_T4
import base64, hashlib, json, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
from IPython.display import HTML, display

gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'], text=True).strip()
print(gpu, flush=True)
if len(gpu.splitlines()) != 1 or 'T4' not in gpu or '7.5' not in gpu:
    raise RuntimeError('Select one Tesla T4 for the fixed-hardware microbenchmark.')

root = Path(tempfile.mkdtemp(prefix='vllm_gate_up_t4_', dir='/content'))
for name, (encoded, expected) in json.loads({json.dumps(bundle)!r}).items():
    data = base64.b64decode(encoded)
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(name + ' checksum mismatch')
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

python = Path('/content/vllm_upstream_be09292/.venv/bin/python')
if not python.is_file():
    if shutil.which('uv') is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=True)
    installer = root / 'cloud/install_upstream_wheel_colab.py'
    exec(compile(installer.read_bytes(), str(installer), 'exec'), {{'__name__': '__main__'}})

prepare = """
from importlib.metadata import version
from huggingface_hub import snapshot_download
assert 'be09292f0' in version('vllm'), version('vllm')
print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',
      revision='7ae557604adf67be50417f59c2c2f167def9a775',
      allow_patterns=['*.json', 'model.safetensors', 'merges.txt']))
"""
snapshot = Path(subprocess.check_output([str(python), '-c', prepare], text=True).strip().splitlines()[-1])
with (snapshot / 'model.safetensors').open('rb') as checkpoint:
    expected = 'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe'
    if hashlib.file_digest(checkpoint, 'sha256').hexdigest() != expected:
        raise RuntimeError('Unexpected Qwen checkpoint hash')

output = root / {output_name!r}
subprocess.run([str(python), '-u', str(root / 'benchmarks' / {benchmark!r}),
                '--snapshot', str(snapshot), '--native-vllm', *{flags!r},
                '--activation-workload', str(root / 'results/artifacts/decode_lookup_20261118/lookup_workload.json'),
                '--output', str(output)], check=True)
if {cuda_mma!r}:
    ptx = output.with_suffix('.sm_75.ptx')
    contents = ptx.read_text()
    if '.target sm_75' not in contents or 'mma.sync.aligned.m16n8k8' not in contents:
        raise RuntimeError('Missing expected SM75 Tensor Core instructions')
    archive = output.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in (output, ptx):
            bundle.write(path, path.name)
    output = archive
data = output.read_bytes()
print('GATE_UP_EVIDENCE', output, len(data), hashlib.sha256(data).hexdigest(), flush=True)
display(HTML('<a download="' + output.name + '" href="data:application/octet-stream;base64,'
             + base64.b64encode(data).decode() + '">下载 T4 gate/up 微基准结果</a>'))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cuda-mma', action='store_true', help='Benchmark the native Tensor Core CUDA variants')
    args = parser.parse_args()
    code = build(args.cuda_mma)
    compile(code, str(args.output), 'exec')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(code, encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
