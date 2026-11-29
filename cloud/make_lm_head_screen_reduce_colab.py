"""Generate a self-contained Colab runner for the LM-head reduction comparison."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from make_serving_stage1_colab import ROOT


FILES = (
    'cloud/install_upstream_wheel_colab.py',
    'benchmarks/bench_lm_head_screen_reduce.py',
    'benchmarks/bench_lm_head_screen.py',
    'benchmarks/bench_lm_head_traffic.py',
    'benchmarks/bench_lm_head_triton.py',
)


def build(graph_fallback=False, batch_screen=False, batch_tail=False, batch_packed=False):
    batch_experiment = batch_screen or batch_tail or batch_packed
    experiment = 'batch_screen' if batch_experiment else 'graph_fallback' if graph_fallback else 'screen_reduce'
    marker = 'LM_HEAD_REDUCE' if experiment == 'screen_reduce' else f'LM_HEAD_{experiment.upper()}'
    entrypoint = f'benchmarks/bench_lm_head_{experiment}.py'
    files = FILES
    if batch_experiment:
        files = ('cloud/install_upstream_wheel_colab.py', 'benchmarks/bench_lm_head_screen.py',
                 'benchmarks/bench_lm_head_triton.py', 'benchmarks/bench_lm_head_graph_fallback.py', entrypoint)
    elif graph_fallback:
        files += (entrypoint,)
    bundle = {}
    for name in files:
        data = (ROOT / name).read_bytes()
        bundle[name] = (base64.b64encode(data).decode(), hashlib.sha256(data).hexdigest())
    return f"""# QWEN_LM_HEAD_{experiment.upper()}_T4
import base64, hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path

gpu = subprocess.check_output(
    ['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'], text=True).strip()
if gpu != 'Tesla T4, 7.5':
    raise RuntimeError('Expected one Tesla T4, got ' + gpu)
root = Path(tempfile.mkdtemp(prefix='lm_head_{experiment}_', dir='/content'))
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

prepare = '''
from importlib.metadata import version
from huggingface_hub import snapshot_download
assert 'be09292f0' in version('vllm') and version('torch') == '2.14.0+cu130'
print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct',
      revision='7ae557604adf67be50417f59c2c2f167def9a775',
      allow_patterns=['*.json', 'model.safetensors', 'merges.txt']))
'''
snapshot = Path(subprocess.check_output([str(python), '-c', prepare], text=True).strip().splitlines()[-1])
with (snapshot / 'model.safetensors').open('rb') as checkpoint:
    if hashlib.file_digest(checkpoint, 'sha256').hexdigest() != 'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe':
        raise RuntimeError('Unexpected Qwen checkpoint hash')

if {batch_packed!r}:
    args = ['--require-graph-if', '--score-mode', 'simt', '--vocab-tiles', '16',
            '--steps', '32', '--certification', 'absolute']
    runs = [('A1', [*args, '--profile-dir', str(root / 'trace_A1')]),
            ('B', [*args, '--profile-dir', str(root / 'trace_B'), '--packed-order',
                   '--audit-uncertified', '--probe-narrow']),
            ('A2', [*args, '--profile-dir', str(root / 'trace_A2')])]
elif {batch_tail!r}:
    args = ['--require-graph-if', '--score-mode', 'simt', '--vocab-tiles', '16',
            '--steps', '32', '--audit-uncertified']
    runs = [(name, [*args, '--certification', name]) for name in ('strict', 'tie', 'absolute')]
elif {batch_screen!r}:
    runs = [('dot', ['--require-graph-if', '--score-mode', 'dot', '--vocab-tiles', '64',
                     '--profile-dir', str(root / 'trace')]),
            ('simt', ['--require-graph-if', '--score-mode', 'simt', '--vocab-tiles', '16', '32',
                      '--profile-dir', str(root / 'trace')])]
else:
    runs = [('', [])]
reference_flags = None
for name, extra in runs:
    suffix = '_' + name if name else ''
    output = root / ('lm_head_{experiment}_t4' + suffix + '.json')
    cmd = [str(python), '-u', str(root / '{entrypoint}'),
           '--snapshot', str(snapshot), '--output', str(output), *extra]
    print('{marker}_STARTED', output, flush=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as run:
        for line in run.stdout:
            print(line, end='', flush=True)
        if run.wait():
            raise subprocess.CalledProcessError(run.returncode, cmd)
    report = json.loads(output.read_text())
    if {batch_packed!r}:
        flags = [r['flags'] for r in report['results']]
        if reference_flags is None:
            reference_flags = flags
        elif flags != reference_flags:
            raise RuntimeError('Packed rank changed the certification decisions')
    compact = dict(report)
    if {batch_experiment!r}:
        compact['results'] = [dict(batch=r['batch'], vocab_tile=r['vocab_tile'],
                                   batches=len(r['flags']), certified_batches=sum(map(all, r['flags'])),
                                   certified_rows=sum(sum(f) for f in r['flags']),
                                   certified_by_half=[sum(map(all, rows)) for rows in
                                       (r['flags'][:len(r['flags'])//2], r['flags'][len(r['flags'])//2:])],
                                   compiled_score=r['compiled_score'], profile=r.get('profile'),
                                   uncertified=r.get('uncertified'),
                                   rounds=[t['stats_us'] for t in r['rounds']])
                              for r in report['results']]
    elif {graph_fallback!r}:
        compact['certified'] = sum(report['certified'])
        compact['rounds'] = [{{k: r[k] for k in ('wall_summary_us', 'gpu_summary_us')}}
                             for r in report['rounds']]
    else:
        compact['results'] = [dict(block_rows=row['block_rows'], certified=sum(row['certified']),
                                   gpu_medians_us=row['gpu_medians_us'], gpu_samples_us=row['gpu_samples_us'],
                                   rounds=[r['summary_us'] for r in row['rounds']])
                              for row in report['results']]
    print('{marker}_EVIDENCE', json.dumps(dict(compact, arm=name) if {batch_packed!r} else compact), flush=True)
    data = output.read_bytes()
    print('{marker}_PATH', output, len(data), hashlib.sha256(data).hexdigest(), flush=True)
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--graph-fallback', action='store_true')
    modes.add_argument('--batch-screen', action='store_true')
    modes.add_argument('--batch-tail', action='store_true')
    modes.add_argument('--batch-packed', action='store_true')
    args = parser.parse_args()
    source = build(args.graph_fallback, args.batch_screen, args.batch_tail, args.batch_packed)
    compile(source, str(args.output), 'exec')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(source.encode('utf-8'))
