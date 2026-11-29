"""Build the self-contained T4 closed-loop LM-head serving experiment."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from make_serving_stage1_colab import FILES, ROOT


WORKLOAD = 'results/artifacts/decode_lookup_20261118/lookup_workload.json'


def build(smoke, concurrency=False):
    sources = (*FILES, WORKLOAD,
               'benchmarks/qwen_mma_serving.py', 'benchmarks/lm_head_graph_serving.py',
               'benchmarks/bench_lm_head_screen.py', 'benchmarks/bench_lm_head_triton.py')
    entry = 'benchmarks/lm_head_graph_serving.py'
    extra = ['--workload', WORKLOAD]
    if concurrency:
        entry = 'benchmarks/lm_head_graph_concurrency.py'
        sources += (entry,)
        extra = ['--count', '4'] if smoke else []
    elif smoke:
        extra.append('--smoke')
    bundle = {}
    for name in sources:
        data = (ROOT / name).read_bytes()
        bundle[name] = (base64.b64encode(data).decode(), hashlib.sha256(data).hexdigest())
    return f"""# VLLM_MRV2_LM_HEAD_CONDITIONAL_GRAPH_T4
import base64, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path

gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap',
                               '--format=csv,noheader'], text=True).strip()
if gpu != 'Tesla T4, 7.5':
    raise RuntimeError('Expected one Tesla T4, got ' + gpu)
root = Path(tempfile.mkdtemp(prefix='lm_head_graph_serving_', dir='/content'))
for name, (encoded, expected) in json.loads({json.dumps(bundle)!r}).items():
    data = base64.b64decode(encoded)
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError('Checksum mismatch for ' + name)
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

python = Path('/content/vllm_upstream_be09292/.venv/bin/python')
if not python.is_file():
    if shutil.which('uv') is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=True)
    installer = root / 'cloud/install_upstream_wheel_colab.py'
    exec(compile(installer.read_bytes(), str(installer), 'exec'), {{'__name__': '__main__'}})
output = root / 'serving'
extra = [str(root / value) if value == {WORKLOAD!r} else value for value in {extra!r}]
command = [str(python), '-u', str(root / {entry!r}), '--output', str(output), *extra]
print('LM_HEAD_GRAPH_SERVING_STARTED', output, flush=True)
try:
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as run:
        for line in run.stdout:
            print(line, end='', flush=True)
        if run.wait():
            raise subprocess.CalledProcessError(run.returncode, command)
finally:
    report = output / 'report.json'
    if report.is_file():
        result = json.loads(report.read_text(encoding='utf-8'))
        for data in result.get('arms', {{}}).values():
            data.get('protected', {{}}).pop('top_logprobs', None)
        print('LM_HEAD_GRAPH_SERVING_EVIDENCE', json.dumps(result), flush=True)
    archive = output.with_suffix('.zip')
    if archive.is_file():
        print('LM_HEAD_GRAPH_SERVING_ARCHIVE', archive, archive.stat().st_size,
              hashlib.sha256(archive.read_bytes()).hexdigest(), flush=True)
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--concurrency', action='store_true')
    args = parser.parse_args()
    source = build(args.smoke, args.concurrency)
    compile(source, str(args.output), 'exec')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(source.encode('utf-8'))
