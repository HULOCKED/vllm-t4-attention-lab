"""Measure single-row screening coverage as vLLM forms wider Decode batches."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import quantiles
from tempfile import TemporaryDirectory
from threading import Barrier
import time

from bench_serving_injection import STEP
from bench_serving_stream import make_requests, send_request, summary
from lm_head_graph_serving import MARKER, checked_installation, make_overlay
from qwen_mma_serving import serving_args


CONCURRENCIES = (1, 2, 4)


def drive(requests, concurrency, port, tag):
    start = time.perf_counter_ns()
    barrier = Barrier(min(concurrency, len(requests)), timeout=30)

    def send(pair):
        ordinal, request = pair
        if ordinal < barrier.parties:
            barrier.wait()
        return send_request(request, port, tag, start)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(send, enumerate(requests)))
    return rows, (time.perf_counter_ns() - start) / 1e6


def strict_stream_gaps(rows):
    gaps = []
    total = 0
    for row in rows:
        chunks = row['chunks']
        total += len(chunks) - 1
        gaps.extend(b['ms'] - a['ms'] for a, b in zip(chunks, chunks[1:])
                    if a['tokens'] == b['tokens'] == 1)
    return dict(p99_ms=quantiles(gaps, n=100, method='inclusive')[-1] if len(gaps) > 1 else None,
                included=len(gaps), omitted=total - len(gaps))


def trace_coverage(events):
    steps_by_thread = defaultdict(list)
    graph_launches = {}
    scores = []
    for event in events:
        if event.get('ph') != 'X':
            continue
        category, name = event.get('cat'), event.get('name', '')
        if category == 'user_annotation' and event.get('dur', 0) > 0:
            match = STEP.fullmatch(name)
            if match:
                start = event['ts']
                thread = event['pid'], event['tid']
                steps_by_thread[thread].append((start, start + event['dur'], tuple(map(int, match.groups()))))
        elif category == 'cuda_runtime' and name == 'cudaGraphLaunch':
            graph_launches[event['args']['correlation']] = event
        elif category == 'kernel' and '_score_bounds' in name:
            scores.append(event)
    if len(steps_by_thread) != 1:
        raise RuntimeError('Expected one vLLM engine thread with forward-step annotations')
    thread, steps = next(iter(steps_by_thread.items()))
    steps.sort()
    starts = [begin for begin, _, _ in steps]
    widths = Counter(f'{d}/{t}' for _, _, (p, _, d, t) in steps if p == 0 and d > 0)
    attributed = Counter()
    used_steps = set()
    for score in scores:
        args = score['args']
        launch = graph_launches.get(args.get('correlation'))
        if not args.get('graph id') or launch is None or (launch['pid'], launch['tid']) != thread:
            attributed['unattributed'] += 1
            continue
        # MRV2 samples after the forward annotation has closed, on the same
        # worker thread. Correlate the GPU kernel to its CPU graph submission.
        index = bisect_right(starts, launch['ts']) - 1
        if index < 0 or launch['ts'] < steps[index][1]:
            attributed['unattributed'] += 1
            continue
        if steps[index][2] != (0, 0, 1, 1) or index in used_steps:
            attributed['out_of_scope'] += 1
            continue
        used_steps.add(index)
        attributed['single_decode'] += 1
    return dict(decode_widths=widths, mixed_steps=sum(bool(p and d) for _, _, (p, _, d, _) in steps),
                pure_decode_tokens=sum(t for _, _, (p, _, _, t) in steps if p == 0),
                scans=len(scores), single_decode_scans=attributed['single_decode'],
                out_of_scope_scans=attributed['out_of_scope'], unattributed_scans=attributed['unattributed'],
                graph_launches=len(graph_launches))


def scope_verified(arms):
    baseline = [a['trace'] for name in ('A1', 'A2') for a in arms[name].values()]
    b = {c: a['trace'] for c, a in arms['B'].items()}
    return (all(t['scans'] == 0 for t in baseline)
            and b['1']['scans'] > 0
            and all(t['scans'] == t['single_decode_scans'] == t['decode_widths'].get('1/1', 0)
                    for t in b.values())
            and all(any(int(w.split('/')[0]) > 1 for w in b[str(c)]['decode_widths']) for c in (2, 4)))


def token_comparison(arms):
    result = {}
    for c in map(str, CONCURRENCIES):
        a1, b, a2 = [arms[name][c]['tokens'] for name in ('A1', 'B', 'A2')]
        unstable, candidate_only = [], []
        for index, (before, candidate, after) in enumerate(zip(a1, b, a2, strict=True)):
            if before != after:
                unstable.append(index)
            elif candidate != before:
                first = next(n for n, (x, y) in enumerate(zip(before, candidate, strict=True), 1) if x != y)
                candidate_only.append(dict(request=index, first_output_ordinal=first,
                                           baseline_token=before[first - 1], candidate_token=candidate[first - 1]))
        result[c] = dict(identical=sum(x == y == z for x, y, z in zip(a1, b, a2, strict=True)),
                         baseline_unstable=unstable, candidate_only=candidate_only)
    return result


def validate(report):
    report['scope_verified'] = scope_verified(report['arms'])
    pairs = report['token_comparison']
    report['status'] = ('PASS' if report['source_unchanged'] and report['scope_verified']
                        and pairs['1']['identical'] == report['count']
                        and not any(v['candidate_only'] for v in pairs.values()) else 'FAIL')


def reanalyze(directory):
    """Reclassify preserved traces without rerunning timed requests."""
    report = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
    if report.get('error') or 'token_comparison' not in report:
        raise RuntimeError('Expected a complete benchmark report')
    for arm, cases in report['arms'].items():
        traces = sorted((directory / arm / 'trace').rglob('rank0.*.pt.trace.json.gz'))
        if len(traces) != len(CONCURRENCIES) or len(cases) != len(CONCURRENCIES):
            raise RuntimeError(f'{arm}: expected one rank0 trace per concurrency')
        for concurrency, trace in zip(CONCURRENCIES, traces, strict=True):
            with gzip.open(trace, 'rt', encoding='utf-8') as stream:
                cases[str(concurrency)]['trace'] = trace_coverage(json.load(stream)['traceEvents'])
    validate(report)
    return report


def experiment(out, port, count, base, candidate, report):
    from run_serving_stage1 import capture, save_json, serving

    workload = make_requests('decode_c1', count, 20261119)
    save_json(out / 'workload.json', workload)
    for arm, overlay in (('A1', base), ('B', candidate), ('A2', base)):
        target = out / arm
        target.mkdir()
        command = serving_args(target, port, capture_sizes=list(range(1, max(CONCURRENCIES) + 1)))
        save_json(target / 'command.json', command)
        print('LM_HEAD_CONCURRENCY_ARM', arm, flush=True)
        report['arms'][arm] = {}
        with serving(target, port, command, overlay, overlay_marker=MARKER):
            for c in CONCURRENCIES:
                drive(workload[:c], c, port, f'{arm}-c{c}-warm')
                rows, elapsed = drive(workload, c, port, f'{arm}-c{c}-timed')
                timed = summary(rows, elapsed)
                timed['single_token_stream_gap'] = strict_stream_gaps(rows)
                save_json(target / f'c{c}-requests.json', rows)
                probes = [dict(r, output_length=17) for r in workload[:c]]
                traces = capture(port, target / 'trace', lambda: drive(probes, c, port, f'{arm}-c{c}-trace'))
                trace_path = next(p for p in traces if p.name.startswith('rank0.'))
                with gzip.open(trace_path, 'rt', encoding='utf-8') as stream:
                    coverage = trace_coverage(json.load(stream)['traceEvents'])
                metrics = dict(timing=timed, trace=coverage)
                print('LM_HEAD_CONCURRENCY_RESULT', arm, c, json.dumps(metrics), flush=True)
                report['arms'][arm][str(c)] = dict(**metrics, tokens=[r['output_token_ids'] for r in rows])


def main():
    from run_serving_stage1 import archive_run, digest, save_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reanalyze', type=Path, help='Analyze an existing run and write a new JSON report')
    parser.add_argument('--port', type=int, default=8069)
    parser.add_argument('--count', type=int, default=24)
    args = parser.parse_args()
    if args.reanalyze is not None:
        report = reanalyze(args.reanalyze)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
        print('LM_HEAD_CONCURRENCY_REANALYZED', args.output, report['status'], flush=True)
        return

    import torch

    if args.count < max(CONCURRENCIES):
        parser.error('--count must cover the widest batch')
    os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '1'
    args.output.mkdir(parents=True)
    report = dict(status='FAIL', gpu=torch.cuda.get_device_name(), count=args.count, arms={},
                  packages={pkg: version(pkg) for pkg in ('vllm', 'torch', 'triton')})
    try:
        source, paths = checked_installation()
        with TemporaryDirectory(prefix='lm_head_concurrency_overlay_') as tmp:
            control, control_diff = make_overlay(source, Path(tmp) / 'base', enabled=False)
            candidate, candidate_diff = make_overlay(source, Path(tmp) / 'candidate', enabled=True)
            (args.output / 'control.patch').write_text(control_diff, encoding='utf-8')
            (args.output / 'candidate.patch').write_text(candidate_diff, encoding='utf-8')
            experiment(args.output, args.port, args.count, control, candidate, report)
        report['token_comparison'] = token_comparison(report['arms'])
        report['source_unchanged'] = all(digest(p.read_bytes()) == exp for p, exp in paths.items())
        validate(report)
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        for values in report['arms'].values():
            for case in values.values():
                case.pop('tokens')
        save_json(args.output / 'report.json', report)
        archive_run(args.output)
    if report['status'] != 'PASS':
        raise RuntimeError('Concurrency verification failed; see persisted report')


if __name__ == '__main__':
    main()
