"""Build a self-contained Tesla T4 RoPE/KV microbenchmark."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from make_serving_stage1_colab import ROOT


def build():
    files = ('cloud/install_upstream_wheel_colab.py', 'benchmarks/bench_rope_kv_decode.py',
             'benchmarks/bench_lm_head_traffic.py', 'benchmarks/bench_lm_head_triton.py',
             'kernels/rope_kv_decode.py')
    bundle = {}
    for relative in files:
        data = (ROOT / relative).read_bytes()
        bundle[relative] = (base64.b64encode(data).decode(), hashlib.sha256(data).hexdigest())
    return f'''# ROPE_KV_DECODE_T4
import base64, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path

gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'], text=True)
if gpu.strip() != 'Tesla T4, 7.5':
    raise RuntimeError('Expected a single Tesla T4: ' + gpu)
root = Path(tempfile.mkdtemp(prefix='rope_kv_decode_', dir='/content'))
for relative, (encoded, digest) in json.loads({json.dumps(bundle)!r}).items():
    data = base64.b64decode(encoded)
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError('Checksum mismatch for ' + relative)
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

python = Path('/content/vllm_upstream_be09292/.venv/bin/python')
if not python.is_file():
    if shutil.which('uv') is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=True)
    installer = root / 'cloud/install_upstream_wheel_colab.py'
    exec(compile(installer.read_bytes(), str(installer), 'exec'), {{'__name__': '__main__'}})
subprocess.run([str(python), '-c', "from importlib.metadata import version; assert 'be09292f0' in version('vllm'); print(version('vllm'))"], check=True)
for layout in ('dense', 'interleaved'):
    report = root / (layout + '.json')
    run = subprocess.run([str(python), '-u', str(root / 'benchmarks/bench_rope_kv_decode.py'),
                          '--native-vllm', '--layout', layout, '--output', str(report)],
                         text=True, capture_output=True)
    if report.is_file():
        print('ROPE_KV_DECODE_EVIDENCE', json.dumps(json.loads(report.read_text())), flush=True)
        print('ROPE_KV_DECODE_PATH', str(report), hashlib.sha256(report.read_bytes()).hexdigest(), flush=True)
    if run.returncode:
        print(run.stdout, run.stderr, flush=True)
        run.check_returncode()
'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = build()
    compile(source, str(args.output), 'exec')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(source.encode('utf-8'))
