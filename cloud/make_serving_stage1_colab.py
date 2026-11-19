"""Build a single copy/paste Colab cell from the versioned experiment sources."""

import argparse
import base64
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = ('cloud/install_upstream_wheel_colab.py', 'benchmarks/bench_serving_stream.py',
         'benchmarks/bench_serving_injection.py', 'benchmarks/bench_serving_chunk_cap.py',
         'benchmarks/bench_serving_decode_drift.py', 'benchmarks/kv_prefill_policy.py',
         'benchmarks/bench_serving_fixed_rate.py', 'benchmarks/bench_serving_decode_gaps.py',
         'benchmarks/greedy_sampler_policy.py',
         'benchmarks/run_serving_stage1.py')


def build(smoke, inject_probe=False, compare_chunk_cap=False, compare_kv_prefill=False,
          diagnose_decode_drift=False, prefill_concurrency=1, shared_prefill_budget=False, compare_fixed_rate=False,
          diagnose_fixed_rate_drift=False, compare_decode_gaps=False, compare_greedy_sampler=False,
          compare_decode_lookup=False, compare_lookup_gate=False):
    bundle = {}
    sources = FILES
    if compare_decode_lookup or compare_lookup_gate:
        sources += ('benchmarks/bench_serving_decode_lookup.py',
                    'results/artifacts/decode_lookup_20261118/lookup_workload.json')
    if compare_lookup_gate:
        sources += ('benchmarks/decode_lookup_gate.py',)
    for name in sources:
        data = (ROOT / name).read_bytes()
        bundle[Path(name).name] = [base64.b64encode(data).decode(), hashlib.sha256(data).hexdigest()]
    return f'''# VLLM_SERVING_STAGE1_20261115 | smoke={smoke}
import base64, hashlib, html, json, shutil, subprocess, sys, tempfile
from pathlib import Path
from IPython.display import HTML, display

gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'], text=True)
print(gpu.strip(), flush=True)
if len(gpu.strip().splitlines()) != 1 or 'T4' not in gpu or '7.5' not in gpu:
    raise RuntimeError('Select a Tesla T4 runtime for this fixed-hardware baseline.')

root = Path(tempfile.mkdtemp(prefix='vllm_serving_stage1_', dir='/content'))
for name, (encoded, expected) in json.loads({json.dumps(bundle)!r}).items():
    data = base64.b64decode(encoded)
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(name + ' checksum mismatch')
    (root / name).write_bytes(data)

python = Path('/content/vllm_upstream_be09292/.venv/bin/python')
if not python.is_file():
    if shutil.which('uv') is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=True)
    installer = root / 'install_upstream_wheel_colab.py'
    exec(compile(installer.read_bytes(), str(installer), 'exec'), {{'__name__': '__main__'}})

command = [str(python), '-u', str(root / 'run_serving_stage1.py'), '--output-root', str(root / 'runs')]
if {smoke!r}:
    command.append('--smoke')
if {inject_probe!r}:
    command.extend(['--inject-probe', '--port', '8016'])
if {compare_chunk_cap!r}:
    command.extend(['--compare-chunk-cap', '--port', '8017'])
if {compare_kv_prefill!r}:
    port = '8030' if {shared_prefill_budget!r} else '8026' if {prefill_concurrency} == 2 else '8021'
    command.extend(['--compare-kv-prefill', '--port', port,
                    '--prefill-concurrency', '{prefill_concurrency}'])
    if {shared_prefill_budget!r}:
        command.append('--shared-prefill-budget')
if {diagnose_decode_drift!r}:
    command.extend(['--diagnose-decode-drift', '--port', '8025'])
if {compare_fixed_rate!r}:
    command.extend(['--compare-fixed-rate', '--port', '8034'])
if {diagnose_fixed_rate_drift!r}:
    command.extend(['--diagnose-fixed-rate-drift', '--port', '8037'])
if {compare_decode_gaps!r}:
    command.extend(['--compare-decode-gaps', '--port', '8040'])
if {compare_greedy_sampler!r}:
    command.extend(['--compare-greedy-sampler', '--port', '8043'])
if {compare_decode_lookup!r}:
    command.extend(['--compare-decode-lookup', str(root / 'lookup_workload.json'), '--port', '8046'])
if {compare_lookup_gate!r}:
    command.extend(['--compare-lookup-gate', str(root / 'lookup_workload.json'), '--port', '8051'])
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
try:
    for line in process.stdout:
        print(line, end='', flush=True)
finally:
    if process.poll() is None:
        process.terminate()
    code = process.wait()
    for archive in (root / 'runs').glob('*.zip'):
        data = archive.read_bytes()
        print('Evidence ZIP', archive, len(data), hashlib.sha256(data).hexdigest(), flush=True)
        if len(data) <= 8_000_000:
            display(HTML('<a download="' + html.escape(archive.name) + '" href="data:application/zip;base64,' +
                         base64.b64encode(data).decode() + '">下载本轮证据 ZIP</a>'))
        else:
            print('Use the Colab Files pane to download the ZIP at the path above.', flush=True)
if code:
    raise RuntimeError(f'Stage 1 run failed (exit {{code}}). Preserve its diagnostic archive.')
'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--inject-probe', action='store_true')
    mode.add_argument('--compare-chunk-cap', action='store_true')
    mode.add_argument('--compare-kv-prefill', action='store_true')
    mode.add_argument('--diagnose-decode-drift', action='store_true')
    mode.add_argument('--compare-fixed-rate', action='store_true')
    mode.add_argument('--diagnose-fixed-rate-drift', action='store_true')
    mode.add_argument('--compare-decode-gaps', action='store_true')
    mode.add_argument('--compare-greedy-sampler', action='store_true')
    mode.add_argument('--compare-decode-lookup', action='store_true')
    mode.add_argument('--compare-lookup-gate', action='store_true')
    parser.add_argument('--prefill-concurrency', type=int, choices=(1, 2), default=1)
    parser.add_argument('--shared-prefill-budget', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.prefill_concurrency > 1 and not args.compare_kv_prefill:
        parser.error('--prefill-concurrency 2 requires --compare-kv-prefill')
    if args.shared_prefill_budget and (not args.compare_kv_prefill or args.prefill_concurrency != 2):
        parser.error('--shared-prefill-budget requires --compare-kv-prefill --prefill-concurrency 2')
    code = build(args.smoke, args.inject_probe, args.compare_chunk_cap, args.compare_kv_prefill,
                 args.diagnose_decode_drift, args.prefill_concurrency, args.shared_prefill_budget,
                 args.compare_fixed_rate, args.diagnose_fixed_rate_drift, args.compare_decode_gaps,
                 args.compare_greedy_sampler, args.compare_decode_lookup, args.compare_lookup_gate)
    compile(code, str(args.output), 'exec')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(code, encoding='utf-8')
    print(args.output)
