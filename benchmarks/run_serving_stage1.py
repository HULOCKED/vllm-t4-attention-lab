"""Run the unpatched T4 streaming baseline and separate diagnostic captures."""

import argparse
from datetime import datetime, timezone
import hashlib
from http.client import HTTPConnection
from importlib.metadata import distribution, distributions, version
import json
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import time
import traceback
import zipfile

from bench_serving_stream import MODEL, REVISION, WORKLOADS, run
from bench_serving_injection import align_trace, paired_trials, run_trial

COMMIT = 'be09292f0904ae594c5eeca401a926baefb90be5'
BASE_SOURCE_SHA256 = 'c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def server_call(port, method, route, timeout):
    connection = HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        connection.request(method, route)
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f'{route}: HTTP {response.status}: {body[:1000]!r}')
        return body
    finally:
        connection.close()


def wait_ready(process, port):
    start = time.monotonic()
    next_message = start + 30
    while time.monotonic() - start < 600:
        if process.poll() is not None:
            raise RuntimeError(f'vLLM exited during startup with {process.returncode}')
        try:
            server_call(port, 'GET', '/health', 2)
            return
        except (OSError, RuntimeError):
            if time.monotonic() >= next_message:
                print(f'Waiting for vLLM: {time.monotonic() - start:.0f}s', flush=True)
                next_message += 30
            time.sleep(1)
    raise TimeoutError('vLLM did not become ready within 600 seconds')


def stop_server(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)


def archive_run(directory):
    files = {p.relative_to(directory).as_posix(): p for p in directory.rglob('*') if p.is_file()}
    manifest = {name: digest(path.read_bytes()) for name, path in files.items()}
    archive = directory.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as out:
        for name, path in files.items():
            out.write(path, name)
        out.writestr('manifest.json', json.dumps(manifest, indent=2))
    with zipfile.ZipFile(archive) as saved:
        if any(digest(saved.read(name)) != value for name, value in manifest.items()):
            raise RuntimeError('Archived evidence differs from source files')
    print(f'STAGE1_ARCHIVE {archive} {archive.stat().st_size} {digest(archive.read_bytes())}', flush=True)


def capture(port, trace_root, execute):
    existing = set(trace_root.rglob('*.pt.trace.json*'))
    server_call(port, 'POST', '/start_profile', 60)
    try:
        execute()
    finally:
        server_call(port, 'POST', '/stop_profile', 240)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        created = set(trace_root.rglob('*.pt.trace.json*')) - existing
        if any(p.name.startswith('rank0.') for p in created):
            return sorted(created)
        time.sleep(1)
    raise RuntimeError('rank0 GPU trace not found')


def run_injection_probe(port, directory, trace_root, smoke):
    for inject in (False, True):
        run_trial(port, 20261113, f'warm-gate-{inject}', inject)

    def save_pair(pair, data):
        save_json(directory / f'pair-{pair}.json', data)
        print('INJECTION_PAIR', pair, data['paired_gap_delta_ms'], flush=True)

    timing = paired_trials(port, 1 if smoke else 8, save_pair)
    diagnostics = []
    for index in range(1 if smoke else 2):
        tag = f'profile-injected-{index}'
        target = directory / f'{tag}.json'

        def execute():
            save_json(target, run_trial(port, 20261120 + index, tag, True))

        traces = capture(port, trace_root, execute)
        rank0 = next(p for p in traces if p.name.startswith('rank0.'))
        alignment = align_trace(json.loads(target.read_text(encoding='utf-8')), rank0)
        save_json(directory / f'{tag}-alignment.json', alignment)
        diagnostics.append(dict(files=[p.relative_to(directory).as_posix() for p in traces], **alignment))
        print('INJECTION_TRACE', tag, alignment['status'], alignment['full_prompt_steps'], flush=True)
    result = dict(timing=timing, diagnostics=diagnostics)
    print('INJECTION_RESULT', json.dumps(timing), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8015)
    parser.add_argument('--smoke', action='store_true', help='Short end-to-end smoke, excluded from formal baseline.')
    parser.add_argument('--inject-probe', action='store_true', help='Probe a long request arriving during live Decode.')
    args = parser.parse_args()
    prefix = 'injection' if args.inject_probe else 'stage1'
    directory = args.output_root.resolve() / datetime.now(timezone.utc).strftime(f'{prefix}_%Y%m%d_%H%M%S_%f_utc')
    directory.mkdir(parents=True)
    for source_file in (Path(__file__), Path(__file__).with_name('bench_serving_stream.py'),
                        Path(__file__).with_name('bench_serving_injection.py')):
        (directory / source_file.name).write_bytes(source_file.read_bytes())
    report = dict(status='RUNNING', model=MODEL, revision=REVISION, commit=COMMIT,
                  smoke=args.smoke, benchmark_cases=[], profile_cases={})
    source = None
    process = None

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')

    signal.signal(signal.SIGTERM, interrupt)
    try:
        import torch

        report['gpu'] = torch.cuda.get_device_name()
        report['capability'] = torch.cuda.get_device_capability()
        report['nvidia_smi'] = subprocess.check_output(['nvidia-smi'], text=True)
        report['packages'] = {n: version(n) for n in ('vllm', 'torch', 'triton', 'transformers')}
        if report['capability'] != (7, 5) or 'be09292f0' not in report['packages']['vllm']:
            raise RuntimeError('Expected T4 and the pinned official vLLM wheel')
        installed = distribution('vllm')
        direct_url = json.loads(installed.read_text('direct_url.json') or '{}')
        if f'https://wheels.vllm.ai/{COMMIT}/' not in direct_url.get('url', ''):
            raise RuntimeError('Unexpected vLLM wheel provenance')
        report['wheel_provenance'] = direct_url
        source = Path(installed.locate_file('vllm/v1/attention/ops/triton_unified_attention.py'))
        if digest(source.read_bytes()) != BASE_SOURCE_SHA256:
            raise RuntimeError('Baseline requires the upstream, unmodified Attention source')
        save_json(directory / 'dependencies.json', sorted((d.metadata['Name'], d.version)
                  for d in distributions() if d.metadata['Name']))
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', args.port))
        trace_root = directory / 'trace'
        trace_root.mkdir()
        config = dict(profiler='torch', torch_profiler_dir=str(trace_root),
                      torch_profiler_record_shapes=False, torch_profiler_with_stack=False,
                      torch_profiler_use_gzip=True, ignore_frontend=False)
        command = [str(Path(sys.executable).parent / 'vllm'), 'serve', MODEL,
                   '--revision', REVISION, '--tokenizer-revision', REVISION, '--dtype', 'half',
                   '--host', '127.0.0.1', '--port', str(args.port), '--max-model-len', '2048',
                   '--max-num-seqs', '8', '--max-num-batched-tokens', '2048', '--block-size', '16',
                   '--enable-chunked-prefill', '--no-enable-prefix-caching', '--seed', '0',
                   '--gpu-memory-utilization', '0.8', '--attention-backend', 'TRITON_ATTN',
                   '--generation-config', 'vllm', '--profiler-config', json.dumps(config)]
        report['command'] = command
        server_log = directory / 'server.log'
        with server_log.open('w', encoding='utf-8') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True,
                                       env={**os.environ, 'VLLM_LOGGING_LEVEL': 'INFO'})
            wait_ready(process, args.port)
            if 'Using AttentionBackendEnum.TRITON_ATTN backend.' not in server_log.read_text(encoding='utf-8', errors='replace'):
                raise RuntimeError('Server log did not confirm TRITON_ATTN')
            print('STAGE1_SERVER_READY', flush=True)
            if args.inject_probe:
                report['injection_probe'] = run_injection_probe(args.port, directory, trace_root, args.smoke)
                report['status'] = 'PASS'
                return
            for case in WORKLOADS:
                run(case, 4, 20261114, args.port, f'warm-{case}')
            rng = random.Random(20261115)
            for repeat in range(1 if args.smoke else 3):
                order = list(WORKLOADS)
                rng.shuffle(order)
                for case in order:
                    tag = f'bench-{repeat}-{case}'
                    (directory / f'{tag}-before.prom').write_bytes(server_call(args.port, 'GET', '/metrics', 10))
                    result = run(case, 4 if args.smoke else 16, 20261115 + repeat, args.port, tag)
                    save_json(directory / f'{tag}.json', result)
                    (directory / f'{tag}-after.prom').write_bytes(server_call(args.port, 'GET', '/metrics', 10))
                    report['benchmark_cases'].append(tag)
                    print('STAGE1_BENCH', tag, json.dumps(result['summary']), flush=True)
            for case in (('prefill_c1',) if args.smoke else ('prefill_c1', 'decode_c1', 'mixed_c4')):
                def execute():
                    diagnostic = run(case, 4 if case == 'mixed_c4' else 1, 20261119, args.port, f'profile-{case}')
                    save_json(directory / f'profile-{case}.json', diagnostic)

                created = capture(args.port, trace_root, execute)
                report['profile_cases'][case] = [p.relative_to(directory).as_posix() for p in created]
                print('STAGE1_TRACE', case, report['profile_cases'][case], flush=True)
        report['status'] = 'PASS'
    except BaseException:
        report['status'] = 'FAIL'
        report['error'] = traceback.format_exc()
        if (directory / 'server.log').exists():
            print('\n'.join((directory / 'server.log').read_text(encoding='utf-8', errors='replace').splitlines()[-22:]), flush=True)
        raise
    finally:
        try:
            if process is not None:
                stop_server(process)
            report['baseline_source_sha256'] = digest(source.read_bytes()) if source else None
            if report['status'] == 'PASS' and report['baseline_source_sha256'] != BASE_SOURCE_SHA256:
                raise RuntimeError('Baseline source changed during capture')
        except Exception:
            report['status'] = 'FAIL'
            report['cleanup_error'] = traceback.format_exc()
            raise
        finally:
            save_json(directory / 'report.json', report)
            archive_run(directory)


if __name__ == '__main__':
    main()
