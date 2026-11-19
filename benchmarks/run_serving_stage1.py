"""Run the unpatched T4 streaming baseline and separate diagnostic captures."""

import argparse
from contextlib import contextmanager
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
from tempfile import TemporaryDirectory
import time
import traceback
import zipfile

from bench_serving_stream import MODEL, REVISION, WORKLOADS, phase_means, run
from bench_serving_injection import align_trace, paired_trials, run_trial
from bench_serving_chunk_cap import ARMS, chunk_alignment, compare_arms, observe_arm
from bench_serving_decode_drift import CASES, describe, early_steps, replay, replay_matrix, target_row
from bench_serving_decode_gaps import ARMS as DECODE_GAP_ARMS, SEED as DECODE_GAP_SEED, read_decode_timeline
from bench_serving_fixed_rate import RATES, REQUESTS_PER_RATE, SEED, fixed_rate_summary, replay_fixed_rate
from bench_serving_fixed_rate import DRIFT_ORDINAL, DRIFT_RATE, DRIFT_TARGET, drift_observation, drift_target
from kv_prefill_policy import PINNED_SCHEDULER_SHA256, SHARED_WORK_BUDGET, prepare_overlay
from greedy_sampler_policy import ARGMAX_SHA256, SAMPLER_SHA256, prepare_sampler_overlay, validate_greedy_kernel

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


def serving_command(directory, port, cap=None):
    config = dict(profiler='torch', torch_profiler_dir=str(directory / 'trace'),
                  torch_profiler_record_shapes=False, torch_profiler_with_stack=False,
                  torch_profiler_use_gzip=True, ignore_frontend=False)
    command = [str(Path(sys.executable).parent / 'vllm'), 'serve', MODEL,
               '--revision', REVISION, '--tokenizer-revision', REVISION, '--dtype', 'half',
               '--host', '127.0.0.1', '--port', str(port), '--max-model-len', '2048',
               '--max-num-seqs', '8', '--max-num-batched-tokens', '2048', '--block-size', '16',
               '--enable-chunked-prefill', '--no-enable-prefix-caching', '--seed', '0',
               '--gpu-memory-utilization', '0.8', '--attention-backend', 'TRITON_ATTN',
               '--generation-config', 'vllm', '--profiler-config', json.dumps(config)]
    if cap is not None:
        command.extend(['--long-prefill-token-threshold', str(cap)])
    return command


@contextmanager
def serving(directory, port, command, python_overlay=None, overlay_marker='KV_PREFILL_POLICY_MODULE'):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', port))
    (directory / 'trace').mkdir()
    server_log = directory / 'server.log'
    with server_log.open('w', encoding='utf-8') as log:
        env = {**os.environ, 'VLLM_LOGGING_LEVEL': 'INFO'}
        if python_overlay:
            env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(python_overlay), env.get('PYTHONPATH'))))
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True,
                                   env=env)
        try:
            wait_ready(process, port)
            log_text = server_log.read_text(encoding='utf-8', errors='replace')
            if 'Using AttentionBackendEnum.TRITON_ATTN backend.' not in log_text:
                raise RuntimeError('Server log did not confirm TRITON_ATTN')
            print('STAGE1_SERVER_READY', flush=True)
            yield
            if python_overlay:
                log_text = server_log.read_text(encoding='utf-8', errors='replace')
                if f'{overlay_marker} {python_overlay}' not in log_text:
                    raise RuntimeError('Engine did not execute the isolated Scheduler policy')
        except BaseException:
            print('\n'.join(server_log.read_text(encoding='utf-8', errors='replace').splitlines()[-22:]), flush=True)
            raise
        finally:
            stop_server(process)


def run_chunk_comparison(directory, first_port, count, overlay=None, long_count=1, control_overlay=None):
    timings = {}
    diagnostics = {}
    pure_prefill = {}
    for index, (arm, cap) in enumerate(ARMS):
        if overlay:
            cap = 512
        active_overlay = overlay if arm == 'B' else control_overlay
        trial_dir = directory / arm
        trial_dir.mkdir()
        port = first_port + index
        command = serving_command(trial_dir, port, cap)
        save_json(trial_dir / 'command.json', command)
        print('CHUNK_ARM_START', arm, cap, flush=True)
        with serving(trial_dir, port, command, active_overlay):
            timings[arm] = observe_arm(port, count, trial_dir, save_json, bool(overlay), long_count=long_count)
            save_json(trial_dir / 'timing.json', timings[arm])
            if overlay:
                run('prefill_c1', 2, 20261121, port, 'warm-lone-prefill')
                solo = run('prefill_c1', 8, 20261122, port, 'lone-prefill')
                save_json(trial_dir / 'pure-prefill.json', solo)
                pure_prefill[arm] = solo['summary']

            def execute():
                save_json(trial_dir / 'profile.json',
                          run_trial(port, 20261120, 'profile-chunk', True,
                                    allow_coalesced=bool(overlay), long_count=long_count))

            traces = capture(port, trial_dir / 'trace', execute)
            trial = json.loads((trial_dir / 'profile.json').read_text(encoding='utf-8'))
            rank0 = next(p for p in traces if p.name.startswith('rank0.'))
            alignment = chunk_alignment(trial, rank0, 0 if active_overlay else cap)
            diagnostics[arm] = dict(files=[p.relative_to(directory).as_posix() for p in traces], **alignment)
            save_json(trial_dir / 'alignment.json', diagnostics[arm])
            print('CHUNK_TRACE', arm, json.dumps(diagnostics[arm]), flush=True)
    result = compare_arms(directory, timings)
    if overlay:
        result['pure_prefill'] = pure_prefill
    if long_count > 1:
        result['long_requests_per_wave'] = long_count
    print('CHUNK_RESULT', json.dumps(result), flush=True)
    return dict(**result, diagnostics=diagnostics)


def run_decode_drift(directory, port, count):
    with serving(directory, port, serving_command(directory, port, 512)):
        for case in CASES:
            replay(port, case, True, f'warm-{case}')
        trials = replay_matrix(port, count)
        save_json(directory / 'replays.json', trials)
        observations = describe(trials)
        print('DECODE_DRIFT_REPLAY', json.dumps(observations), flush=True)
        diagnostics = {}
        for case in CASES:
            target = directory / f'profile-{case}.json'

            def execute():
                save_json(target, replay(port, case, True, f'profile-{case}'))

            trace_files = capture(port, directory / 'trace', execute)
            rank0 = next(p for p in trace_files if p.name.startswith('rank0.'))
            trial = json.loads(target.read_text(encoding='utf-8'))
            row = target_row(trial)
            note = early_steps(trial, rank0)
            diagnostics[case] = dict(files=[p.relative_to(directory).as_posix() for p in trace_files],
                                     prefix=row['output_token_ids'][:2], **note)
            print('DECODE_DRIFT_TRACE', case, json.dumps(diagnostics[case]), flush=True)
    return dict(replays_per_case_and_logprob_setting=count, observations=observations, diagnostics=diagnostics)


def run_fixed_rate_comparison(directory, first_port, count, control, candidate):
    measurements = {}
    for i, (arm, _) in enumerate(ARMS):
        output = directory / arm
        output.mkdir()
        port = first_port + i
        command = serving_command(output, port, 512)
        save_json(output / 'command.json', command)
        print('FIXED_RATE_ARM', arm, flush=True)
        with serving(output, port, command, candidate if arm == 'B' else control):
            replay_fixed_rate(port, RATES[-1], 20, SEED - 1, 'fixed-warm')
            results = {}
            for rate in RATES:
                before = server_call(port, 'GET', '/metrics', 10)
                rows = replay_fixed_rate(port, rate, count, SEED + rate, f'fixed-{rate}')
                after = server_call(port, 'GET', '/metrics', 10)
                (output / f'rate-{rate}-before.prom').write_bytes(before)
                (output / f'rate-{rate}-after.prom').write_bytes(after)
                save_json(output / f'rate-{rate}.json', rows)
                queue = phase_means(before.decode(), after.decode())['request_queue_time_seconds']
                metrics = fixed_rate_summary(rows, rate, queue)
                results[str(rate)] = metrics
                print('FIXED_RATE_RESULT', arm, rate, json.dumps(metrics), flush=True)
            measurements[arm] = results
    return dict(requests_per_rate=count, arms=measurements)


def run_fixed_rate_drift(directory, first_port, control, candidate, smoke):
    modes = (False, True) if smoke else (False, False, True, False, True, False)
    result = {}
    for index, (arm, _) in enumerate(ARMS):
        output = directory / arm
        output.mkdir()
        port = first_port + index
        command = serving_command(output, port, 512)
        save_json(output / 'command.json', command)
        print('FIXED_RATE_DRIFT_ARM', arm, flush=True)
        replays = []
        with serving(output, port, command, candidate if arm == 'B' else control):
            replay_fixed_rate(port, DRIFT_RATE, 20, SEED - 1, 'drift-warm')
            for i, scored in enumerate(modes):
                rows = replay_fixed_rate(port, DRIFT_RATE, REQUESTS_PER_RATE, SEED + DRIFT_RATE,
                                         f'drift-10-{i}', score_index=DRIFT_TARGET if scored else None)
                save_json(output / f'replay-{i}.json', rows)
                replays.append(rows)
                print('FIXED_RATE_DRIFT_REPLAY', arm, i, 'scored' if scored else 'plain', flush=True)
        marker = 'FIXED_RATE_DRIFT_STEP '
        steps = [json.loads(line.split(marker, 1)[1]) for line in
                 (output / 'server.log').read_text(encoding='utf-8', errors='replace').splitlines()
                 if marker in line]
        if len(steps) != len(modes):
            raise RuntimeError(f'{arm}: expected {len(modes)} target Decoder steps, found {len(steps)}')
        observations = [dict(scored=scored, **drift_observation(rows, step)) for scored, rows, step in
                        zip(modes, replays, steps, strict=True)]
        save_json(output / 'target-observations.json', observations)
        result[arm] = observations
        print('FIXED_RATE_DRIFT_RESULT', arm, json.dumps(observations), flush=True)
    return dict(target_index=DRIFT_TARGET, output_ordinal=DRIFT_ORDINAL, arms=result)


def run_decode_gap_comparison(directory, first_port, smoke):
    arms = {}
    for index, (arm, mode) in enumerate(DECODE_GAP_ARMS):
        output = directory / arm
        output.mkdir()
        port = first_port + index
        command = serving_command(output, port)
        command.extend(['--compilation-config', json.dumps(dict(mode=3, cudagraph_mode=mode))])
        save_json(output / 'command.json', command)
        print('DECODE_GAP_ARM', arm, mode, flush=True)
        with serving(output, port, command):
            run('decode_c1', 4, DECODE_GAP_SEED, port, 'decode-gap-warm')
            measured = run('decode_c1', 2 if smoke else 12, DECODE_GAP_SEED, port, 'decode-gap-timed')
            save_json(output / 'timing.json', measured)

            def execute():
                save_json(output / 'profile.json', run('decode_c1', 1, DECODE_GAP_SEED, port, 'decode-gap-profile'))

            captures = capture(port, output / 'trace', execute)
            rank0 = next(path for path in captures if path.name.startswith('rank0.'))
            timeline = read_decode_timeline(rank0, mode != 'NONE')
            save_json(output / 'decode-timeline.json', timeline)
        arms[arm] = dict(mode=mode, traces=[path.relative_to(directory).as_posix() for path in captures],
                         timing=measured['summary'], decode_steps=timeline['decode_steps'],
                         graph_replay_steps=timeline['graph_replay_steps'], per_step=timeline['per_step'],
                         sums=timeline['sums'], between_decode_steps_gap_us=timeline['between_decode_steps_gap_us'])
        print('DECODE_GAP_RESULT', arm, json.dumps(arms[arm]), flush=True)
    return arms


def run_greedy_comparison(directory, first_port, sampler, smoke):
    result = {}
    with TemporaryDirectory(prefix='greedy_sampler_') as temporary:
        overlay, patch, sha = prepare_sampler_overlay(sampler, Path(temporary))
        helper = overlay / 'vllm/v1/worker/gpu/sample/greedy_argmax.py'
        helper_sha = digest(helper.read_bytes())
        cases = validate_greedy_kernel(helper)
        save_json(directory / 'kernel-correctness.json', cases)
        print('GREEDY_KERNEL_VALIDATION', json.dumps(cases), flush=True)
        (directory / 'greedy_sampler.patch').write_text(patch)
        for i, (arm, _) in enumerate(DECODE_GAP_ARMS):
            output = directory / arm
            output.mkdir()
            port = first_port + i
            command = serving_command(output, port)
            save_json(output / 'command.json', command)
            print('GREEDY_ARM', arm, flush=True)
            with serving(output, port, command, overlay if arm == 'B' else None,
                         overlay_marker='GREEDY_SAMPLER_FASTPATH'):
                run('decode_c1', 4, DECODE_GAP_SEED, port, 'greedy-warm')
                timed = run('decode_c1', 2 if smoke else 24, DECODE_GAP_SEED, port, 'greedy-timed')
                save_json(output / 'timing.json', timed)

                def execute():
                    save_json(output / 'profile.json', run('decode_c1', 1, DECODE_GAP_SEED, port, 'greedy-profile'))

                traces = capture(port, output / 'trace', execute)
            result[arm] = dict(timing=timed['summary'], traces=[p.relative_to(directory).as_posix() for p in traces])
            print('GREEDY_RESULT', arm, json.dumps(result[arm]), flush=True)
    if (digest(sampler.read_bytes()) != SAMPLER_SHA256 or
            digest(sampler.with_name('greedy_argmax.py').read_bytes()) != ARGMAX_SHA256):
        raise RuntimeError('Installed Sampler changed')
    return dict(base_sha256=SAMPLER_SHA256, patched_sha256=sha, argmax_base_sha256=ARGMAX_SHA256,
                argmax_patched_sha256=helper_sha, arms=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8015)
    parser.add_argument('--smoke', action='store_true', help='Short end-to-end smoke, excluded from formal baseline.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--inject-probe', action='store_true', help='Probe a long request arriving during live Decode.')
    mode.add_argument('--compare-chunk-cap', action='store_true', help='Run the 0 / 512 / 0 cap comparison.')
    mode.add_argument('--compare-kv-prefill', action='store_true', help='Compare static 512 with prefix-aware policy.')
    mode.add_argument('--diagnose-decode-drift', action='store_true', help='Replay a static baseline token difference.')
    mode.add_argument('--compare-fixed-rate', action='store_true', help='Compare shared and per-request budgets at fixed arrival rates.')
    mode.add_argument('--diagnose-fixed-rate-drift', action='store_true', help='Replay request 77 and record its output step.')
    mode.add_argument('--compare-decode-gaps', action='store_true', help='Compare single-request Decode with CUDA Graph on and off.')
    mode.add_argument('--compare-greedy-sampler', action='store_true', help='Compare all-greedy sampling fastpath with the default sampler.')
    mode.add_argument('--compare-decode-lookup', type=Path, metavar='WORKLOAD',
                      help='Compare n-gram lookup against the default Decode path.')
    mode.add_argument('--compare-lookup-gate', type=Path, metavar='WORKLOAD',
                      help='Compare stock n-gram with committed-history admission.')
    parser.add_argument('--prefill-concurrency', type=int, choices=(1, 2), default=1)
    parser.add_argument('--shared-prefill-budget', action='store_true')
    args = parser.parse_args()
    if args.prefill_concurrency > 1 and not args.compare_kv_prefill:
        parser.error('--prefill-concurrency 2 requires --compare-kv-prefill')
    if args.shared_prefill_budget and (not args.compare_kv_prefill or args.prefill_concurrency != 2):
        parser.error('--shared-prefill-budget requires --compare-kv-prefill --prefill-concurrency 2')
    prefix = 'stage1'
    if args.compare_kv_prefill:
        prefix = 'kv_prefill_c2' if args.prefill_concurrency == 2 else 'kv_prefill'
        if args.shared_prefill_budget:
            prefix = 'kv_prefill_shared'
    elif args.compare_fixed_rate:
        prefix = 'kv_prefill_fixed_rate'
    elif args.diagnose_fixed_rate_drift:
        prefix = 'kv_prefill_fixed_rate_drift'
    elif args.compare_decode_gaps:
        prefix = 'decode_gaps'
    elif args.compare_greedy_sampler:
        prefix = 'greedy_sampler'
    elif args.compare_decode_lookup or args.compare_lookup_gate:
        prefix = 'lookup_gate' if args.compare_lookup_gate else 'decode_lookup'
    elif args.compare_chunk_cap:
        prefix = 'chunk_cap'
    elif args.inject_probe:
        prefix = 'injection'
    elif args.diagnose_decode_drift:
        prefix = 'decode_drift'
    directory = args.output_root.resolve() / datetime.now(timezone.utc).strftime(f'{prefix}_%Y%m%d_%H%M%S_%f_utc')
    directory.mkdir(parents=True)
    for source_file in (Path(__file__), Path(__file__).with_name('bench_serving_stream.py'),
                        Path(__file__).with_name('bench_serving_injection.py'),
                        Path(__file__).with_name('bench_serving_chunk_cap.py'),
                        Path(__file__).with_name('bench_serving_decode_drift.py'),
                        Path(__file__).with_name('bench_serving_decode_gaps.py'),
                        Path(__file__).with_name('greedy_sampler_policy.py'),
                        Path(__file__).with_name('bench_serving_fixed_rate.py'),
                        Path(__file__).with_name('kv_prefill_policy.py')):
        (directory / source_file.name).write_bytes(source_file.read_bytes())
    if args.compare_decode_lookup or args.compare_lookup_gate:
        lookup_sources = ['bench_serving_decode_lookup.py']
        if args.compare_lookup_gate:
            lookup_sources.append('decode_lookup_gate.py')
        for name in lookup_sources:
            (directory / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    report = dict(status='RUNNING', model=MODEL, revision=REVISION, commit=COMMIT,
                  smoke=args.smoke, benchmark_cases=[], profile_cases={})
    source = None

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
        if args.compare_decode_lookup or args.compare_lookup_gate:
            from bench_serving_decode_lookup import run_lookup_comparison

            if args.compare_lookup_gate:
                from decode_lookup_gate import SOURCE_PATH, SOURCE_SHA256, prepare_lookup_overlay

                scheduler = Path(installed.locate_file('vllm/' + SOURCE_PATH.as_posix()))
                (directory / 'upstream_async_scheduler.py').write_bytes(scheduler.read_bytes())
                with TemporaryDirectory(prefix='lookup_gate_') as temporary:
                    overlay, patch, modified_hash = prepare_lookup_overlay(scheduler, Path(temporary))
                    (directory / 'lookup_gate.patch').write_text(patch, encoding='utf-8')
                    report['gate_source'] = dict(original_sha256=SOURCE_SHA256, modified_sha256=modified_hash)
                    trial = run_lookup_comparison(directory, args.port, args.compare_lookup_gate, args.smoke, overlay)
                if digest(scheduler.read_bytes()) != SOURCE_SHA256:
                    raise RuntimeError('Installed async Scheduler changed during comparison')
                report['decode_lookup_gate'] = trial
            else:
                trial = run_lookup_comparison(directory, args.port, args.compare_decode_lookup, args.smoke)
                report['decode_lookup'] = trial
            if not trial['active_on_repetition_control']:
                raise RuntimeError('No accepted draft tokens on the repetition control')
            report['status'] = 'PASS' if trial['outputs_identical'] else 'TOKEN_MISMATCH'
            return
        if args.compare_greedy_sampler:
            sampler = Path(installed.locate_file('vllm/v1/worker/gpu/sample/sampler.py'))
            (directory / 'upstream_gpu_sampler.py').write_bytes(sampler.read_bytes())
            (directory / 'upstream_greedy_argmax.py').write_bytes(sampler.with_name('greedy_argmax.py').read_bytes())
            report['greedy_sampler'] = run_greedy_comparison(directory, args.port, sampler, args.smoke)
            report['status'] = 'PASS'
            return
        if args.compare_decode_gaps:
            report['decode_gap_comparison'] = run_decode_gap_comparison(directory, args.port, args.smoke)
            report['status'] = 'PASS'
            return
        if args.diagnose_decode_drift:
            report['command'] = serving_command(directory, args.port, 512)
            report['decode_drift'] = run_decode_drift(directory, args.port, 1 if args.smoke else 12)
            report['status'] = 'PASS'
            return
        if args.compare_chunk_cap or args.compare_kv_prefill or args.compare_fixed_rate or args.diagnose_fixed_rate_drift:
            scheduler = Path(installed.locate_file('vllm/v1/core/sched/scheduler.py'))
            scheduler_source = scheduler.read_text(encoding='utf-8')
            if 'long_prefill_token_threshold' not in scheduler_source:
                raise RuntimeError('Pinned wheel Scheduler does not expose the planned cap')
            (directory / 'upstream_scheduler.py').write_bytes(scheduler.read_bytes())
            count = 1 if args.smoke else 8
            if args.compare_kv_prefill or args.compare_fixed_rate or args.diagnose_fixed_rate_drift:
                shared = args.shared_prefill_budget or args.compare_fixed_rate or args.diagnose_fixed_rate_drift
                trace_target = (drift_target()['prompt'][:12], DRIFT_ORDINAL) if args.diagnose_fixed_rate_drift else None
                with TemporaryDirectory(prefix='kv_prefill_') as temporary:
                    home = Path(temporary)
                    overlay, patch, sha = prepare_overlay(scheduler, home / 'candidate', shared_budget=shared,
                                                          trace_target=trace_target)
                    (directory / 'kv_prefill.patch').write_text(patch, encoding='utf-8')
                    report['kv_policy'] = dict(base_sha256=PINNED_SCHEDULER_SHA256, patched_sha256=sha)
                    control_overlay = None
                    if shared:
                        control_overlay, control_patch, control_sha = prepare_overlay(scheduler, home / 'control',
                                                                                     trace_target=trace_target)
                        (directory / 'control_prefill.patch').write_text(control_patch, encoding='utf-8')
                        report['kv_policy'].update(control_sha256=control_sha, shared_work_budget=SHARED_WORK_BUDGET)
                    if args.diagnose_fixed_rate_drift:
                        report['fixed_rate_drift'] = run_fixed_rate_drift(
                            directory, args.port, control_overlay, overlay, args.smoke)
                    elif args.compare_fixed_rate:
                        report['fixed_rate'] = run_fixed_rate_comparison(
                            directory, args.port, 10 if args.smoke else REQUESTS_PER_RATE, control_overlay, overlay)
                    else:
                        report['chunk_cap'] = run_chunk_comparison(directory, args.port, count, overlay,
                                                                  long_count=args.prefill_concurrency,
                                                                  control_overlay=control_overlay)
                if digest(scheduler.read_bytes()) != PINNED_SCHEDULER_SHA256:
                    raise RuntimeError('Installed Scheduler changed during comparison')
            else:
                report['chunk_cap'] = run_chunk_comparison(directory, args.port, count)
            report['status'] = 'PASS'
            return
        trace_root = directory / 'trace'
        command = serving_command(directory, args.port)
        report['command'] = command
        with serving(directory, args.port, command):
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
        raise
    finally:
        try:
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
