"""Build a self-contained Tesla T4 RoPE/KV microbenchmark."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from make_serving_stage1_colab import FILES, ROOT

WORKLOAD = 'results/artifacts/decode_lookup_20261118/lookup_workload.json'


def build(serving=False, smoke=False, activation_probe=False):
    files = ('cloud/install_upstream_wheel_colab.py', 'benchmarks/bench_rope_kv_decode.py',
             'benchmarks/bench_lm_head_traffic.py', 'benchmarks/bench_lm_head_triton.py',
             'kernels/rope_kv_decode.py')
    if serving:
        files = tuple(dict.fromkeys((*files, *FILES, 'benchmarks/rope_kv_serving.py',
                                     'benchmarks/qwen_mma_serving.py', WORKLOAD)))
    bundle = {}
    for relative in files:
        data = (ROOT / relative).read_bytes()
        bundle[relative] = (base64.b64encode(data).decode(), hashlib.sha256(data).hexdigest())
    return f'''# ROPE_KV_DECODE_T4 | activation_probe={activation_probe}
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
for layout in {() if activation_probe else ('dense', 'interleaved')!r}:
    report = root / (layout + '.json')
    run = subprocess.run([str(python), '-u', str(root / 'benchmarks/bench_rope_kv_decode.py'),
                          '--native-vllm', '--triton-cache', '--layout', layout, '--output', str(report)],
                         text=True, capture_output=True)
    if report.is_file():
        print('ROPE_KV_DECODE_EVIDENCE', json.dumps(json.loads(report.read_text())), flush=True)
        print('ROPE_KV_DECODE_PATH', str(report), hashlib.sha256(report.read_bytes()).hexdigest(), flush=True)
    if run.returncode:
        print(run.stdout, run.stderr, flush=True)
        run.check_returncode()
if {serving!r}:
    output = root / 'serving'
    command = [str(python), '-u', str(root / 'benchmarks/rope_kv_serving.py'),
               '--workload', str(root / {WORKLOAD!r}), '--output', str(output)]
    if {activation_probe!r}:
        command.append('--activation-probe')
    elif {smoke!r}:
        command.append('--smoke')
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as run:
        for line in run.stdout:
            print(line, end='', flush=True)
        returncode = run.wait()
    report_path = output / 'report.json'
    report = None
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        print('ROPE_KV_SERVING_EVIDENCE', json.dumps(report), flush=True)
    archive = output.with_suffix('.zip')
    if archive.is_file():
        data = archive.read_bytes()
        print('ROPE_KV_SERVING_ARCHIVE', archive, len(data), hashlib.sha256(data).hexdigest(), flush=True)
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)
    if report is None or report.get('status') != 'PASS':
        raise RuntimeError('RoPE/KV service verification did not pass; see report and archive above.')
'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--serving', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--activation-probe', action='store_true')
    args = parser.parse_args()
    if (args.smoke or args.activation_probe) and not args.serving:
        parser.error('--smoke and --activation-probe require --serving')
    source = build(args.serving, args.smoke, args.activation_probe)
    compile(source, str(args.output), 'exec')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(source.encode('utf-8'))
