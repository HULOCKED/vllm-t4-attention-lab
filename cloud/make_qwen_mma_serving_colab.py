"""Build the standalone Colab runner for the Qwen MMA serving experiment."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from make_serving_stage1_colab import FILES, ROOT


WORKLOAD = 'results/artifacts/decode_lookup_20261118/lookup_workload.json'


def build(smoke, diagnose_drift=False, precise_silu=False, isolate_drift=False, mma_chains=1,
          check_epilogue=False):
    extra = ('benchmarks/qwen_mma_serving.py', 'benchmarks/bench_qwen_gate_up_native.py',
             'benchmarks/bench_qwen_gate_up_swiglu.py', 'benchmarks/bench_lm_head_traffic.py',
             'benchmarks/bench_lm_head_triton.py', 'kernels/qwen_swiglu_mma.cu', WORKLOAD)
    bundle = {}
    for name in (*FILES, *extra):
        data = (ROOT / name).read_bytes()
        bundle[name] = (base64.b64encode(data).decode(), hashlib.sha256(data).hexdigest())
    experiment = 'qwen_mma_drift_t4' if diagnose_drift else 'qwen_mma_serving_t4'
    if isolate_drift:
        experiment = 'qwen_mma_isolation_t4'
    if precise_silu:
        experiment += '_precise_silu'
    if mma_chains != 1:
        experiment += f'_chains{mma_chains}'
    return f'''# VLLM_QWEN_MMA_SERVING_T4
import base64, hashlib, html, json, shutil, subprocess, sys, tempfile
from pathlib import Path
from IPython.display import HTML, display

gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'], text=True).strip()
if len(gpu.splitlines()) != 1 or 'T4' not in gpu or '7.5' not in gpu:
    raise RuntimeError(f'Expected one Tesla T4, got {{gpu!r}}')
print('QWEN_MMA_GPU', gpu, flush=True)
root = Path(tempfile.mkdtemp(prefix='qwen_mma_serving_', dir='/content'))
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

output = root / {experiment!r}
command = [str(python), '-u', str(root / 'benchmarks/qwen_mma_serving.py'),
           '--kernel', str(root / 'kernels/qwen_swiglu_mma.cu'), '--workload', str(root / {WORKLOAD!r}),
           '--output', str(output)]
if {smoke!r}:
    command.append('--smoke')
if {diagnose_drift!r}:
    command.append('--diagnose-drift')
if {isolate_drift!r}:
    command.append('--isolate-drift')
if {precise_silu!r}:
    command.append('--precise-silu')
command.extend(['--mma-chains', str({mma_chains!r})])
if {check_epilogue!r}:
    command.append('--check-epilogue')
try:
    subprocess.run(command, check=True)
finally:
    report_path = output / 'report.json'
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding='utf-8'))
        arms = report.pop('arms', {{}})
        if arms:
            report['mismatches'] = {{arm: {{group: result['mismatches'] for group, result in data['groups'].items()}}
                                    for arm, data in arms.items()}}
        print('QWEN_MMA_RUN_EVIDENCE', json.dumps(report), flush=True)
    archive = output.with_suffix('.zip')
    if archive.is_file():
        data = archive.read_bytes()
        print('QWEN_MMA_SERVING_EVIDENCE', archive, len(data), hashlib.sha256(data).hexdigest(), flush=True)
        if len(data) < 8_000_000:
            display(HTML('<a download="' + html.escape(archive.name) + '" href="data:application/zip;base64,'
                         + base64.b64encode(data).decode() + '">下载端到端结果 ZIP</a>'))
'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--diagnose-drift', action='store_true')
    mode.add_argument('--isolate-drift', action='store_true')
    parser.add_argument('--precise-silu', action='store_true')
    parser.add_argument('--mma-chains', type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument('--check-epilogue', action='store_true')
    args = parser.parse_args()
    code = build(args.smoke, args.diagnose_drift, args.precise_silu, args.isolate_drift,
                 args.mma_chains, args.check_epilogue)
    compile(code, str(args.output), 'exec')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(code.encode('utf-8'))
