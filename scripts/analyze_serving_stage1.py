"""Read GPU/CPU activity from a Kineto trace and audit stage-1 serving archives."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import statistics
import re
import sys
from tempfile import TemporaryDirectory
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from bench_serving_stream import WORKLOADS, make_requests, phase_means, summarize_shapes, summary
from bench_serving_injection import GATE_TOKENS, WINDOW_TOKENS, align_trace, long_requests
from bench_serving_chunk_cap import ARMS, TRIAL_SEED, chunk_alignment, compare_arms, trial_metrics
from bench_serving_decode_drift import CASES, SEED, TARGET, describe, early_steps, target_row
from bench_serving_decode_gaps import ARMS as DECODE_GAP_ARMS, SEED as DECODE_GAP_SEED
from bench_serving_decode_gaps import decode_timeline, graph_off_gap_split
from bench_serving_decode_lookup import GATE_SPEC_CONFIG, SPEC_CONFIG, first_difference, spec_counts, workload as lookup_workload
from decode_lookup_gate import SOURCE_SHA256 as LOOKUP_SCHED_SHA256, patch_async_scheduler
from bench_serving_fixed_rate import RATES, REQUESTS_PER_RATE, SEED as FIXED_RATE_SEED
from bench_serving_fixed_rate import arrival_schedule, fixed_rate_summary
from bench_serving_fixed_rate import DRIFT_ORDINAL, DRIFT_RATE, DRIFT_TARGET, drift_observation, drift_target
from kv_prefill_policy import PINNED_SCHEDULER_SHA256, SHARED_WORK_BUDGET, patch_scheduler, trace_drift_step
from run_serving_stage1 import BASE_SOURCE_SHA256, COMMIT
from greedy_sampler_policy import ARGMAX_SHA256, SAMPLER_SHA256, patch_argmax, patch_sampler


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(data):
    if data.startswith(b'\x1f\x8b'):
        data = gzip.decompress(data)
    return json.loads(data)


def gpu_step_spans(events):
    steps = defaultdict(list)
    for event in events:
        if (event.get('cat') == 'gpu_user_annotation' and
                re.fullmatch(r'execute_context_\d+\(\d+\)_generation_\d+\(\d+\)', event['name'])):
            steps[event['name']].append(event['dur'])
    return {name: dict(count=len(spans), min_us=round(min(spans), 3),
                       p50_us=round(statistics.median(spans), 3), max_us=round(max(spans), 3))
            for name, spans in sorted(steps.items())}


def analyze_trace(events):
    complete = [e for e in events if e.get('ph') == 'X' and e.get('dur', 0) > 0]
    gpu = sorted((e for e in complete if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')),
                 key=lambda e: e['ts'])
    kernels = [e for e in gpu if e['cat'] == 'kernel']
    if not kernels:
        return dict(status='no_gpu_kernel_events', categories=dict(Counter(e.get('cat', '') for e in complete)))
    device_ids = {e.get('args', {}).get('device', e.get('pid')) for e in gpu}
    require(len(device_ids) == 1, f'Analyze one GPU per trace, got {device_ids}')
    # Union the intervals across streams, otherwise overlapped kernels are counted twice.
    busy = []
    for event in gpu:
        start, end = event['ts'], event['ts'] + event['dur']
        if busy and start <= busy[-1][1]:
            busy[-1][1] = max(busy[-1][1], end)
        else:
            busy.append([start, end])
    begin, end = busy[0][0], busy[-1][1]
    busy_us = sum(right - left for left, right in busy)
    gaps = [(right, next_left) for (_, right), (next_left, _) in zip(busy, busy[1:])]
    runtime = [e for e in complete if e.get('cat') in ('cuda_runtime', 'cuda_driver')]
    runtime = [e for e in runtime if e['ts'] < end and e['ts'] + e['dur'] > begin]
    launches = [e for e in runtime if 'launch' in e['name'].lower()]
    syncs = [e for e in runtime if 'synchronize' in e['name'].lower()]

    def host_table(items):
        grouped = defaultdict(list)
        for e in items:
            grouped[e['name']].append(e['dur'])
        return {name: dict(count=len(durations), total_host_scope_us=round(sum(durations), 3),
                           median_host_scope_us=round(statistics.median(durations), 3))
                for name, durations in sorted(grouped.items())}

    def overlaps(items, left, right):
        return sorted({e['name'] for e in items if e['ts'] < right and e['ts'] + e['dur'] > left})

    def busy_overlap(event):
        left, right = event['ts'], event['ts'] + event['dur']
        return sum(max(0, min(b, right) - max(a, left)) for a, b in busy)

    kernel_times = Counter()
    for e in kernels:
        kernel_times[e['name']] += e['dur']
    annotations = Counter(e['name'] for e in complete if e.get('cat') == 'user_annotation')
    return dict(status='ok', span_us=round(end - begin, 3), gpu_event_union_us=round(busy_us, 3),
                gap_us=round(sum(right - left for left, right in gaps), 3),
                gpu_event_coverage_pct=round(100 * busy_us / (end - begin), 3),
                kernel_count=len(kernels), memory_event_count=len(gpu) - len(kernels),
                top_kernel_sum_us=[[name, round(us, 3)] for name, us in kernel_times.most_common(8)],
                user_annotations=annotations.most_common(12),
                gpu_step_annotation_spans=gpu_step_spans(complete),
                host_launch_apis=host_table(launches), host_sync_apis=host_table(syncs),
                longest_sync_scopes=[dict(api=e['name'], duration_us=round(e['dur'], 3),
                                          gpu_active_overlap_us=round(busy_overlap(e), 3))
                                     for e in sorted(syncs, key=lambda e: e['dur'], reverse=True)[:5]],
                largest_gaps=[dict(offset_us=round(left - begin, 3), duration_us=round(right - left, 3),
                                   overlapping_host_launch=overlaps(launches, left, right),
                                   overlapping_host_sync=overlaps(syncs, left, right))
                              for left, right in sorted(gaps, key=lambda g: g[1] - g[0], reverse=True)[:8]],
                caveat='First to last recorded GPU event, not hardware SM utilization. CPU overlap is association only.')


def compare_stream_gaps(rows, threshold_ms=50):
    # The single-output requests are the long-prefill workload in this matrix.
    windows = [dict(index=row['index'], send_ms=row['started_ms'],
                    first_token_ms=row['started_ms'] + row['chunks'][0]['ms'])
               for row in rows if row['output_length'] == 1]
    gaps = []
    for row in rows:
        for ordinal, (left, right) in enumerate(zip(row['chunks'], row['chunks'][1:]), start=1):
            duration = right['ms'] - left['ms']
            if duration < threshold_ms:
                continue
            start = row['started_ms'] + left['ms']
            end = row['started_ms'] + right['ms']
            overlaps = [dict(index=w['index'], overlap_ms=round(
                min(end, w['first_token_ms']) - max(start, w['send_ms']), 6),
                gap_end_minus_first_token_ms=round(end - w['first_token_ms'], 6))
                for w in windows if w['send_ms'] < end and start < w['first_token_ms']]
            gaps.append(dict(index=row['index'], after_output_event=ordinal,
                             start_ms=round(start, 6), end_ms=round(end, 6),
                             duration_ms=round(duration, 6), overlapping_long_requests=overlaps))
    return dict(threshold_ms=threshold_ms, long_request_client_windows=windows,
                gaps_concurrent_with_long_request=sum(bool(g['overlapping_long_requests']) for g in gaps),
                gaps=gaps)


def audit_injection(z, report, files_verified):
    probe = report['injection_probe']
    count = 1 if report['smoke'] else 8
    pair_effects = []
    control_gaps, injected_gaps, long_ttfts, anchor_tokens = [], [], [], []
    matching_token_sequences = 0
    for i in range(count):
        pair = json.loads(z.read(f'pair-{i}.json'))
        control, injected = (pair['arms'][arm] for arm in ('control', 'injected'))
        seed = 20261116 + i
        expected = make_requests('decode_c4', 3, seed)
        require(control['seed'] == injected['seed'] == seed, f'Pair {i}: seed differs')
        require(control['injected'] is None and injected['injected']['started_ms'] == injected['anchor_ms'],
                f'Pair {i}: misplaced injection')
        long_request = make_requests('prefill_c1', 1, seed ^ 0x271A)[0]
        require(injected['injected']['prompt'] == long_request['prompt'] and
                len(injected['injected']['output_token_ids']) == 1, f'Pair {i}: wrong long request')
        for trial in (control, injected):
            require(len(trial['requests']) == len(trial['windows']) == len(expected), f'Pair {i}: missing stream')
            for row, window, request in zip(trial['requests'], trial['windows'], expected, strict=True):
                require(all(row[key] == value for key, value in request.items()) and
                        len(row['output_token_ids']) == request['output_length'] and
                        len(row['chunks']) == request['output_length'] and
                        all(c['tokens'] == 1 for c in row['chunks']), f'Pair {i}: unexpected workload')
                times = [c['ms'] + row['started_ms'] for c in row['chunks']]
                anchor = sum(t <= trial['anchor_ms'] for t in times)
                require(anchor == window['tokens_at_anchor'] and
                        GATE_TOKENS <= anchor <= len(times) - WINDOW_TOKENS, f'Pair {i}: invalid gate')
                gaps = [b - a for a, b in zip(times[anchor-1:anchor+WINDOW_TOKENS-1], times[anchor:anchor+WINDOW_TOKENS])]
                require(max(gaps) == window['max_gap_ms'], f'Pair {i}: gap differs')
        effects = [b['max_gap_ms'] - a['max_gap_ms']
                   for a, b in zip(control['windows'], injected['windows'], strict=True)]
        require(effects == pair['paired_gap_delta_ms'], f'Pair {i}: effect differs')
        pair_effects.append(statistics.median(effects))
        control_gaps.extend(w['max_gap_ms'] for w in control['windows'])
        injected_gaps.extend(w['max_gap_ms'] for w in injected['windows'])
        long_ttfts.append(injected['injected']['chunks'][0]['ms'])
        anchor_tokens.extend(w['tokens_at_anchor'] for arm in (control, injected) for w in arm['windows'])
        matching_token_sequences += sum(a['output_token_ids'] == b['output_token_ids']
                                        for a, b in zip(control['requests'], injected['requests'], strict=True))
    require(probe['timing'] == dict(pairs=count, median_pair_effect_ms=statistics.median(pair_effects),
                                   pair_effects_ms=pair_effects), 'Paired summary differs')
    require(len(probe['diagnostics']) == (1 if report['smoke'] else 2), 'Missing diagnostic trace')
    for index, diagnostic in enumerate(probe['diagnostics']):
        raw = json.loads(z.read(f'profile-injected-{index}.json'))
        expected_alignment = json.loads(z.read(f'profile-injected-{index}-alignment.json'))
        trace = next(p for p in diagnostic['files'] if p.startswith('trace/rank0.'))
        actual_alignment = align_trace(raw, io.BytesIO(z.read(trace)))
        require(actual_alignment == expected_alignment and
                diagnostic == dict(files=diagnostic['files'], **expected_alignment), 'Alignment differs')
    observed = dict(control_short_gap_p50_ms=statistics.median(control_gaps),
                    injected_short_gap_p50_ms=statistics.median(injected_gaps),
                    long_ttft_p50_ms=statistics.median(long_ttfts),
                    anchor_token_range=[min(anchor_tokens), max(anchor_tokens)],
                    matching_short_token_sequences=matching_token_sequences, compared_short_sequences=len(control_gaps))
    return dict(status='PASS', files_verified=files_verified, smoke=report['smoke'], observed=observed, **probe)


def summarize_chunk_kernels(alignment, trial, trace):
    if alignment['status'] != 'aligned':
        return []
    kernels = [e for e in trace['traceEvents'] if e.get('ph') == 'X' and e.get('cat') == 'kernel']
    offset_us = (trial['epoch_origin_ns'] - trace['baseTimeNanoseconds']) / 1000
    result = []
    prefix = 0
    for chunk in alignment['chunks']:
        start_us = chunk['start_ms'] * 1000 + offset_us
        end_us = chunk['end_ms'] * 1000 + offset_us
        totals = Counter()
        attention_launches = 0
        for kernel in kernels:
            overlap_us = min(end_us, kernel['ts'] + kernel['dur']) - max(start_us, kernel['ts'])
            if overlap_us > 0:
                totals[kernel['name']] += overlap_us / 1000
                attention_launches += kernel['name'] == 'kernel_unified_attention'
        attention_ms = totals['kernel_unified_attention']
        query = chunk['context_tokens']
        multi = 'context_requests' in chunk
        result.append(dict(prefill_tokens=query, prior_prefill_tokens=None if multi else prefix,
                           ideal_causal_pairs=None if multi else query * prefix + query * (query + 1) // 2,
                           gpu_step_span_ms=round((end_us - start_us) / 1000, 6),
                           attention_kernel_sum_ms=round(attention_ms, 6),
                           other_kernel_sum_ms=round(totals.total() - attention_ms, 6),
                           attention_launches=attention_launches,
                           top_kernels_ms=[(name, round(ms, 6)) for name, ms in totals.most_common(5)]))
        if multi:
            result[-1]['context_requests'] = chunk['context_requests']
        prefix += query
    return result


def output_differences(baseline, trial, trial_index):
    result = []
    base_rows = [*baseline['requests'], *long_requests(baseline)]
    trial_rows = [*trial['requests'], *long_requests(trial)]
    for a, b in zip(base_rows, trial_rows, strict=True):
        mismatches = [(i, left, right) for i, (left, right) in
                      enumerate(zip(a['output_token_ids'], b['output_token_ids'], strict=True), 1)
                      if left != right]
        if not mismatches:
            continue
        ordinal, left, right = mismatches[0]

        def relative_to_injection(row, arm):
            remaining = ordinal
            for event in row['chunks']:
                remaining -= event['tokens']
                if remaining <= 0:
                    return round(row['started_ms'] + event['ms'] - arm['anchor_ms'], 6)
            raise ValueError('Divergent token has no SSE event')

        result.append(dict(trial=trial_index, seed=trial['seed'], request_index=b['index'],
                           first_different_token=ordinal, token_ids=[left, right],
                           differing_positions=len(mismatches),
                           first_difference_from_injection_ms=[
                               relative_to_injection(a, baseline), relative_to_injection(b, trial)]))
    return result


def audit_chunk_cap(z, report, files_verified):
    chunk = report['chunk_cap']
    count = 1 if report['smoke'] else 8
    long_count = chunk.get('long_requests_per_wave', 1)
    require(long_count in (1, 2), 'Unsupported number of injected requests')
    require(count == chunk['trials_per_arm'], 'Incorrect trial count')
    upstream_scheduler = z.read('upstream_scheduler.py')
    require(b'long_prefill_token_threshold' in upstream_scheduler, 'Missing Scheduler source')
    policy = report.get('kv_policy')
    shared = bool(policy and 'shared_work_budget' in policy)
    if policy:
        require(policy['base_sha256'] == PINNED_SCHEDULER_SHA256, 'Unexpected base Scheduler SHA')
        require(hashlib.sha256(patch_scheduler(upstream_scheduler, shared).encode()).hexdigest() ==
                policy['patched_sha256'], 'Candidate Scheduler SHA differs')
    if shared:
        require(long_count == 2 and policy['shared_work_budget'] == SHARED_WORK_BUDGET,
                'Shared-work comparison configuration differs')
        require(hashlib.sha256(patch_scheduler(upstream_scheduler).encode()).hexdigest() ==
                policy['control_sha256'], 'Control Scheduler SHA differs')
    timings = {}
    diagnostics = {}
    kernel_times = {}
    solo = {}
    solo_outputs = {}
    coalesced_events = {}
    coalesced_trials = set()
    mismatched_outputs = {}
    send_skew = {}
    normalized_commands = []
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        for arm, cap in ARMS:
            candidate = bool(policy) and (shared or arm == 'B')
            if policy:
                cap = 512
                log = z.read(f'{arm}/server.log')
                require((b'KV_PREFILL_POLICY_MODULE ' in log) == candidate,
                        f'{arm}: unexpected Scheduler provenance')
                if shared:
                    expected_path = b'/candidate/python_overlay/' if arm == 'B' else b'/control/python_overlay/'
                    require(any(expected_path in line for line in log.splitlines()
                                if b'KV_PREFILL_POLICY_MODULE ' in line), f'{arm}: loaded the wrong overlay')
                pure = json.loads(z.read(f'{arm}/pure-prefill.json'))
                expected = make_requests('prefill_c1', 8, 20261122)
                require(len(pure['requests']) == len(expected) and
                        all(r['prompt'] == e['prompt'] and len(r['output_token_ids']) == 1
                            for r, e in zip(pure['requests'], expected, strict=True)), f'{arm}: solo workload drift')
                solo_outputs[arm] = [row['output_token_ids'] for row in pure['requests']]
                solo[arm] = summary(pure['requests'], pure['summary']['duration_ms'])
                require(solo[arm] == pure['summary'], f'{arm}: solo timing differs')
            command = json.loads(z.read(f'{arm}/command.json'))
            require(command[command.index('--long-prefill-token-threshold') + 1] == str(cap),
                    f'{arm}: wrong cap')
            for flag in ('--long-prefill-token-threshold', '--port', '--profiler-config'):
                command[command.index(flag) + 1] = '<arm-specific>'
            normalized_commands.append(command)
            (root / arm).mkdir()
            for index in range(count):
                name = f'{arm}/trial-{index}.json'
                (root / name).write_bytes(z.read(name))
            trials = [json.loads((root / arm / f'trial-{index}.json').read_bytes()) for index in range(count)]
            require([t['seed'] for t in trials] == list(range(TRIAL_SEED, TRIAL_SEED + count)),
                    f'{arm}: seed drift')
            if long_count > 1:
                skew = []
                for t in trials:
                    longs = long_requests(t)
                    prompts = make_requests('prefill_c1', long_count, t['seed'] ^ 0x271A)
                    require(len(longs) == long_count and
                            all(r['prompt'] == e['prompt'] and len(r['output_token_ids']) == 1
                                for r, e in zip(longs, prompts, strict=True)), f'{arm}: long workload drift')
                    posted = [r['started_ms'] for r in longs]
                    require(min(posted) == t['anchor_ms'], f'{arm}: injection anchor differs')
                    skew.append(max(posted) - min(posted))
                send_skew[arm] = dict(p50_ms=statistics.median(skew), max_ms=max(skew))
            timings[arm] = [trial_metrics(t) for t in trials]
            if policy:
                event_counts = [sum(c['tokens'] > 1 for row in trial['requests'] for c in row['chunks'])
                                for trial in trials]
                coalesced_events[arm] = sum(event_counts)
                coalesced_trials.update(i for i, total in enumerate(event_counts) if total)
            require(timings[arm] == json.loads(z.read(f'{arm}/timing.json')), f'{arm}: timing differs')
            stored = json.loads(z.read(f'{arm}/alignment.json'))
            trace = next(p for p in stored['files'] if p.startswith(f'{arm}/trace/rank0.'))
            trial = json.loads(z.read(f'{arm}/profile.json'))
            trace_bytes = z.read(trace)
            actual = chunk_alignment(trial, io.BytesIO(trace_bytes), 0 if candidate else cap)
            diagnostics[arm] = dict(files=stored['files'], **actual)
            require(diagnostics[arm] == stored, f'{arm}: trace alignment differs')
            kernel_times[arm] = summarize_chunk_kernels(actual, trial, read_json(trace_bytes))
        require(all(cmd == normalized_commands[0] for cmd in normalized_commands), 'Server commands drifted')
        recalculated = dict(**compare_arms(root, timings), diagnostics=diagnostics)
        if long_count > 1:
            recalculated['long_requests_per_wave'] = long_count
        if policy:
            recalculated['pure_prefill'] = solo
            for arm in ('B', 'A2'):
                differences = []
                for index in range(count):
                    member = f'trial-{index}.json'
                    a = json.loads((root / 'A1' / member).read_bytes())
                    b = json.loads((root / arm / member).read_bytes())
                    differences.extend(output_differences(a, b, index))
                mismatched_outputs[arm] = differences
    require(recalculated == chunk, 'Chunk comparison summary differs')
    audited = dict(status='PASS', files_verified=files_verified, smoke=report['smoke'],
                   chunk_kernel_times=kernel_times, **recalculated)
    if long_count > 1:
        audited['long_request_send_skew'] = send_skew
        paired_gap_deltas = [b['short_max_gap_ms'] -
                             statistics.mean((a['short_max_gap_ms'], c['short_max_gap_ms']))
                             for a, b, c in zip(timings['A1'], timings['B'], timings['A2'], strict=True)]
        uncoalesced = [delta for i, delta in enumerate(paired_gap_deltas) if i not in coalesced_trials]
        audited['short_gap_sse_sensitivity'] = dict(
            paired_delta_ms=paired_gap_deltas, excluded_trial_indices=sorted(coalesced_trials),
            uncoalesced_pair_count=len(uncoalesced),
            uncoalesced_median_delta_ms=statistics.median(uncoalesced) if uncoalesced else None)
    if policy:
        audited['kv_policy'] = policy
        audited['coalesced_timing_events'] = coalesced_events
        audited['output_mismatches_vs_a1'] = mismatched_outputs
        audited['solo_output_matches_vs_a1'] = {
            arm: sum(a == b for a, b in zip(solo_outputs['A1'], outputs, strict=True))
            for arm, outputs in solo_outputs.items() if arm != 'A1'
        }
    return audited


def audit_decode_drift(z, report, files_verified):
    drift = report['decode_drift']
    count = 1 if report['smoke'] else 12
    trials = json.loads(z.read('replays.json'))
    require(Counter((t['case'], t['scored']) for t in trials) ==
            {(c, scored): count for c in CASES for scored in (False, True)}, 'Replay matrix differs')
    expected = make_requests('decode_c4', 3, SEED)
    for trial in trials:
        rows = trial['requests']
        intended = [expected[TARGET]] if trial['case'] == 'solo' else expected
        require(len(rows) == len(intended), 'Wrong replay size')
        for row, request in zip(rows, intended, strict=True):
            require(all(row[k] == v for k, v in request.items()) and
                    len(row['output_token_ids']) == request['output_length'] and
                    sum(c['tokens'] for c in row['chunks']) == request['output_length'],
                    'Wrong replay request or response')
            require((len(row.get('top_logprobs', [])) == request['output_length']) == trial['scored'],
                    'Wrong logprob capture mode')
    observations = describe(trials)
    require(observations == drift['observations'], 'Replay observations differ')
    require(set(drift['diagnostics']) == set(CASES), 'Incomplete replay traces')
    for case, diagnostic in drift['diagnostics'].items():
        trial = json.loads(z.read(f'profile-{case}.json'))
        trace = next(name for name in diagnostic['files'] if name.startswith('trace/rank0.'))
        steps = early_steps(trial, io.BytesIO(z.read(trace)))
        require(diagnostic == dict(files=diagnostic['files'], prefix=target_row(trial)['output_token_ids'][:2],
                                   **steps), 'Replay trace alignment differs')
    return dict(status='PASS', files_verified=files_verified, smoke=report['smoke'], **drift)


def audit_fixed_rate(z, report, files_verified):
    matrix = report['fixed_rate']
    count = 10 if report['smoke'] else REQUESTS_PER_RATE
    require(matrix['requests_per_rate'] == count, 'Incorrect fixed-rate sample size')
    require(set(matrix['arms']) == {arm for arm, _ in ARMS}, 'Unexpected fixed-rate arms')
    upstream = z.read('upstream_scheduler.py')
    policy = report['kv_policy']
    require(policy['base_sha256'] == hashlib.sha256(upstream).hexdigest() == PINNED_SCHEDULER_SHA256,
            'Fixed-rate base Scheduler differs')
    require(policy['shared_work_budget'] == SHARED_WORK_BUDGET, 'Fixed-rate shared budget differs')
    for shared, field in ((True, 'patched_sha256'), (False, 'control_sha256')):
        require(hashlib.sha256(patch_scheduler(upstream, shared).encode()).hexdigest() == policy[field],
                f'Fixed-rate Scheduler hash mismatch: {field}')

    commands, tokens, phase_metrics = {}, {}, {}
    for arm, _ in ARMS:
        log = z.read(f'{arm}/server.log')
        role = 'candidate' if arm == 'B' else 'control'
        markers = [line for line in log.splitlines() if b'KV_PREFILL_POLICY_MODULE ' in line]
        require(markers and all(f'/{role}/python_overlay/'.encode() in line for line in markers),
                f'{arm}: loaded the wrong Scheduler overlay')
        command = json.loads(z.read(f'{arm}/command.json'))
        require(command[command.index('--long-prefill-token-threshold') + 1] == '512', f'{arm}: wrong cap')
        for flag in ('--port', '--profiler-config'):
            command[command.index(flag) + 1] = '<arm-specific>'
        commands[arm] = command
        require(set(matrix['arms'][arm]) == {str(rate) for rate in RATES}, f'{arm}: unexpected offered rates')
        tokens[arm], phase_metrics[arm] = {}, {}
        for rate in RATES:
            tag = f'{arm}/rate-{rate}'
            rows = json.loads(z.read(tag + '.json'))
            expected = arrival_schedule(rate, count, FIXED_RATE_SEED + rate)
            require(len(rows) == count, f'{tag}: incorrect request count')
            for row, scheduled in zip(rows, expected, strict=True):
                require(all(row[key] == value for key, value in scheduled.items()), f'{tag}: workload drift')
                chunks = row['chunks']
                times = [c['ms'] for c in chunks]
                require(times and times == sorted(times) and 0 < times[0] <= times[-1] <= row['e2e_ms']
                        and row['started_ms'] >= row['planned_ms'] - 0.001, f'{tag}: invalid timing')
                usage = row['usage']
                length = scheduled['output_length']
                require(row['finish_reason'] == 'length' and len(row['output_token_ids']) == length
                        and sum(c['tokens'] for c in chunks) == length
                        and usage['prompt_tokens'] == len(row['prompt']) and usage['completion_tokens'] == length
                        and (usage.get('prompt_tokens_details') or {}).get('cached_tokens') in (None, 0),
                        f'{tag}: invalid token counts or cache hit')
            phases = phase_means(z.read(tag + '-before.prom').decode(), z.read(tag + '-after.prom').decode())
            queue = phases['request_queue_time_seconds']
            require(queue and queue['observations'] == count, f'{tag}: unexpected queue histogram sample size')
            require(fixed_rate_summary(rows, rate, queue) == matrix['arms'][arm][str(rate)],
                    f'{tag}: metrics differ')
            tokens[arm][rate] = [row['output_token_ids'] for row in rows]
            phase_metrics[arm][str(rate)] = phases
    require(commands['A1'] == commands['B'] == commands['A2'], 'Fixed-rate server flags differ')

    output_drift = {}
    for rate in RATES:
        output_drift[str(rate)] = {}
        for ref, trial in (('A1', 'A2'), ('A1', 'B'), ('A2', 'B')):
            pairs = zip(tokens[ref][rate], tokens[trial][rate], strict=True)
            output_drift[str(rate)][f'{ref}_vs_{trial}'] = [i for i, (a, b) in enumerate(pairs) if a != b]
    return dict(status='PASS', smoke=report['smoke'], files_verified=files_verified,
                **matrix, server_phases=phase_metrics, exact_output_mismatch_indices=output_drift)


def audit_fixed_rate_drift(z, report, files_verified):
    capture = report['fixed_rate_drift']
    require((capture['target_index'], capture['output_ordinal']) == (DRIFT_TARGET, DRIFT_ORDINAL),
            'Unexpected Decode replay target')
    require(set(capture['arms']) == {arm for arm, _ in ARMS}, 'Missing replay arm')
    upstream = z.read('upstream_scheduler.py')
    policy = report['kv_policy']
    require(policy['base_sha256'] == hashlib.sha256(upstream).hexdigest() == PINNED_SCHEDULER_SHA256,
            'Replay base Scheduler differs')
    require(policy['shared_work_budget'] == SHARED_WORK_BUDGET, 'Replay shared budget differs')
    for shared, field in ((True, 'patched_sha256'), (False, 'control_sha256')):
        source = trace_drift_step(patch_scheduler(upstream, shared), drift_target()['prompt'][:12], DRIFT_ORDINAL)
        require(hashlib.sha256(source.encode()).hexdigest() == policy[field], f'Replay Scheduler differs: {field}')
    modes = (False, True) if report['smoke'] else (False, False, True, False, True, False)
    expected = arrival_schedule(DRIFT_RATE, REQUESTS_PER_RATE, FIXED_RATE_SEED + DRIFT_RATE)
    commands = {}
    for arm, _ in ARMS:
        lines = z.read(f'{arm}/server.log').decode().splitlines()
        role = 'candidate' if arm == 'B' else 'control'
        markers = [line for line in lines if 'KV_PREFILL_POLICY_MODULE ' in line]
        require(markers and all(f'/{role}/python_overlay/' in line for line in markers), f'{arm}: wrong overlay')
        command = json.loads(z.read(f'{arm}/command.json'))
        require(command[command.index('--long-prefill-token-threshold') + 1] == '512', f'{arm}: wrong cap')
        for flag in ('--port', '--profiler-config'):
            command[command.index(flag) + 1] = '<arm-specific>'
        commands[arm] = command
        marker = 'FIXED_RATE_DRIFT_STEP '
        steps = [json.loads(line.split(marker, 1)[1]) for line in lines if marker in line]
        require(len(steps) == len(modes), f'{arm}: missing or extra target step')
        rebuilt = []
        for i, (scored, step) in enumerate(zip(modes, steps, strict=True)):
            tag = f'{arm}/replay-{i}'
            rows = json.loads(z.read(tag + '.json'))
            require(len(rows) == len(expected), f'{tag}: request count differs')
            for row, scheduled in zip(rows, expected, strict=True):
                require(all(row[k] == v for k, v in scheduled.items()), f'{tag}: workload drift')
                require(row['finish_reason'] == 'length' and len(row['output_token_ids']) == row['output_length']
                        and sum(c['tokens'] for c in row['chunks']) == row['output_length'], f'{tag}: invalid response')
                expected_scores = row['output_length'] if scored and row['index'] == DRIFT_TARGET else 0
                require(len(row.get('top_logprobs', [])) == expected_scores, f'{tag}: wrong score instrumentation')
            rebuilt.append(dict(scored=scored, **drift_observation(rows, step)))
        require(rebuilt == capture['arms'][arm] == json.loads(z.read(f'{arm}/target-observations.json')),
                f'{arm}: target observations differ')
    require(commands['A1'] == commands['B'] == commands['A2'], 'Replay server flags differ')
    return dict(status='PASS', smoke=report['smoke'], files_verified=files_verified, **capture)


def audit_decode_gaps(z, report, files_verified):
    matrix = report['decode_gap_comparison']
    require(set(matrix) == {arm for arm, _ in DECODE_GAP_ARMS}, 'Missing CUDA Graph comparison arms')
    commands, outputs = {}, {}
    graph_off = None
    for arm, mode in DECODE_GAP_ARMS:
        command = json.loads(z.read(f'{arm}/command.json'))
        config_index = command.index('--compilation-config') + 1
        require(json.loads(command[config_index]) == dict(mode=3, cudagraph_mode=mode),
                f'{arm}: unexpected compilation config')
        log = z.read(f'{arm}/server.log').decode()
        require("'mode': <CompilationMode.VLLM_COMPILE: 3>" in log and f"'cudagraph_mode': <CUDAGraphMode.{mode}:" in log,
                f'{arm}: EngineCore did not report the intended comparison mode')
        for flag in ('--port', '--profiler-config', '--compilation-config'):
            command[command.index(flag) + 1] = '<arm-specific>'
        commands[arm] = command
        for name, count in (('timing', 2 if report['smoke'] else 12), ('profile', 1)):
            case = json.loads(z.read(f'{arm}/{name}.json'))
            rows = case['requests']
            require(case['case'] == 'decode_c1' and case['seed'] == DECODE_GAP_SEED
                    and case['concurrency_limit'] == 1 and len(rows) == count, f'{arm}/{name}: wrong workload')
            for row, expected in zip(rows, make_requests('decode_c1', count, DECODE_GAP_SEED), strict=True):
                require(all(row[key] == value for key, value in expected.items()) and row['finish_reason'] == 'length'
                        and len(row['output_token_ids']) == sum(chunk['tokens'] for chunk in row['chunks']) == 64,
                        f'{arm}/{name}: unexpected response')
            recomputed = summary(rows, case['summary']['duration_ms'])
            require(recomputed == case['summary'], f'{arm}/{name}: timing summary differs')
            if name == 'timing':
                outputs[arm] = [r['output_token_ids'] for r in rows]
                require(recomputed == matrix[arm]['timing'], f'{arm}: wrong published timing')
        traces = matrix[arm]['traces']
        rank0 = [name for name in traces if name.startswith(f'{arm}/trace/rank0.')]
        require(len(rank0) == 1, f'{arm}: expected one rank0 trace')
        events = read_json(z.read(rank0[0]))['traceEvents']
        timeline = decode_timeline(events, mode != 'NONE')
        require(timeline == json.loads(z.read(f'{arm}/decode-timeline.json')), f'{arm}: trace metrics differ')
        require(matrix[arm]['mode'] == mode and all(matrix[arm][key] == value
                for key, value in timeline.items() if key != 'steps'), f'{arm}: reported trace metrics differ')
        if mode == 'NONE':
            graph_off = graph_off_gap_split(events)
            require(abs(sum(graph_off.values()) - timeline['sums']['gap_us']) < 0.01, f'{arm}: incomplete gap split')
    require(commands['A1'] == commands['B'] == commands['A2'], 'Comparison flags changed outside CUDA Graph mode')
    mismatches = {}
    for ref, trial in (('A1', 'A2'), ('A1', 'B'), ('A2', 'B')):
        mismatches[f'{ref}_vs_{trial}'] = [i for i, (a, b) in enumerate(zip(outputs[ref], outputs[trial], strict=True)) if a != b]
    return dict(status='PASS', files_verified=files_verified, smoke=report['smoke'], arms=matrix,
                exact_output_mismatch_indices=mismatches, graph_off_gap_split_us=graph_off)


def greedy_sampling_trace(events, optimized, expected_samples):
    kernels = sorted((event for event in events if event.get('cat') == 'kernel'
                      and event.get('ph') == 'X' and event.get('dur', 0) > 0), key=lambda event: event['ts'])
    first, tail = ('_argmax_partial', ('_argmax_finish',)) if optimized else (
        '_gumbel_sample_kernel', ('ArgMaxOps', 'scatter_gather'))
    alternative = '_gumbel_sample_kernel' if optimized else '_argmax_partial'
    require(not any(event['name'] == alternative for event in kernels), 'Unexpected alternate sampling kernel')
    spans, activities = [], []
    for index, event in enumerate(kernels):
        if event['name'] != first:
            continue
        chain = kernels[index:index + len(tail) + 1]
        require(len(chain) == len(tail) + 1 and all(name in step['name']
                for name, step in zip(tail, chain[1:], strict=True)), 'Unexpected sampling kernel sequence')
        spans.append(chain[-1]['ts'] + chain[-1]['dur'] - event['ts'])
        activities.extend(step['dur'] for step in chain)
    require(len(spans) == expected_samples, 'Wrong number of profiled samples')
    return dict(samples=len(spans), kernels=len(activities), kernel_sum_us=round(sum(activities), 3),
                gpu_span_sum_us=round(sum(spans), 3), median_gpu_span_us=round(statistics.median(spans), 3))


def audit_greedy_sampler(z, report, files_verified):
    trial = report['greedy_sampler']
    source = z.read('upstream_gpu_sampler.py')
    require(hashlib.sha256(source).hexdigest() == trial['base_sha256'] == SAMPLER_SHA256,
            'Unexpected GPU Sampler baseline')
    require(hashlib.sha256(patch_sampler(source).encode()).hexdigest() == trial['patched_sha256'],
            'Greedy sampler patch differs')
    helper = z.read('upstream_greedy_argmax.py')
    require(hashlib.sha256(helper).hexdigest() == trial['argmax_base_sha256'] == ARGMAX_SHA256
            and hashlib.sha256(patch_argmax(helper).encode()).hexdigest() == trial['argmax_patched_sha256'],
            'Greedy argmax helper differs')
    cases = json.loads(z.read('kernel-correctness.json'))
    expected = {(dtype, rows, vocab, edge) for dtype in ('torch.float16', 'torch.float32', 'torch.bfloat16')
                for rows, vocab in ((1, 4096), (3, 4097), (1, 151936), (8, 151936))
                for edge in ('random', 'ties', 'masked', 'nan', 'all_masked')}
    require(len(cases) == len(expected) and
            {(c['dtype'], c['rows'], c['vocab'], c['edge']) for c in cases} == expected, 'Kernel cases incomplete')
    commands, outputs, trace_metrics = {}, {}, {}
    require(set(trial['arms']) == {'A1', 'B', 'A2'}, 'Missing greedy comparison arm')
    for arm in ('A1', 'B', 'A2'):
        log = z.read(f'{arm}/server.log').decode()
        require(('GREEDY_SAMPLER_FASTPATH ' in log) == (arm == 'B'), f'{arm}: unexpected fastpath provenance')
        require("'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE:" in log, f'{arm}: CUDA Graph mode changed')
        command = json.loads(z.read(f'{arm}/command.json'))
        for flag in ('--port', '--profiler-config'):
            command[command.index(flag) + 1] = '<arm-specific>'
        commands[arm] = command
        for phase, count in (('timing', 2 if report['smoke'] else 24), ('profile', 1)):
            data = json.loads(z.read(f'{arm}/{phase}.json'))
            rows = data['requests']
            require(len(rows) == count and data['concurrency_limit'] == 1 and data['seed'] == DECODE_GAP_SEED,
                    f'{arm}/{phase}: wrong workload')
            for row, scheduled in zip(rows, make_requests('decode_c1', count, DECODE_GAP_SEED), strict=True):
                require(all(row[k] == v for k, v in scheduled.items()) and row['finish_reason'] == 'length'
                        and len(row['output_token_ids']) == sum(c['tokens'] for c in row['chunks']) == 64,
                        f'{arm}/{phase}: response mismatch')
            require(summary(rows, data['summary']['duration_ms']) == data['summary'], f'{arm}/{phase}: metrics differ')
            if phase == 'timing':
                require(data['summary'] == trial['arms'][arm]['timing'], f'{arm}: published metrics differ')
                outputs[arm] = [r['output_token_ids'] for r in rows]
        rank0 = [n for n in trial['arms'][arm]['traces'] if n.startswith(f'{arm}/trace/rank0.')]
        require(len(rank0) == 1, f'{arm}: missing GPU trace')
        events = read_json(z.read(rank0[0]))['traceEvents']
        trace_metrics[arm] = analyze_trace(events)
        trace_metrics[arm]['sampling_chain'] = greedy_sampling_trace(events, arm == 'B', len(rows[0]['output_token_ids']))
        trace_metrics[arm]['sampling_kernel_counts'] = dict(Counter(e['name'] for e in events
            if e.get('cat') == 'kernel' and any(name in e['name'] for name in ('gumbel', '_argmax_partial', '_argmax_finish'))))
    require(commands['A1'] == commands['B'] == commands['A2'], 'Greedy server flags differ')
    mismatches = {f'{a}_vs_{b}': [i for i, (x, y) in enumerate(zip(outputs[a], outputs[b], strict=True)) if x != y]
                  for a, b in (('A1', 'A2'), ('A1', 'B'), ('A2', 'B'))}
    return dict(status='PASS', files_verified=files_verified, smoke=report['smoke'], **trial,
                kernel_cases=cases, exact_output_mismatch_indices=mismatches, diagnostics=trace_metrics)


def audit_decode_lookup(z, report, files_verified):
    gated = 'decode_lookup_gate' in report
    trial = report['decode_lookup_gate' if gated else 'decode_lookup']
    settings = GATE_SPEC_CONFIG if gated else SPEC_CONFIG
    require(trial['spec_config'] == settings, 'Unexpected n-gram settings')
    if gated:
        original = z.read('upstream_async_scheduler.py')
        source = report['gate_source']
        require(hashlib.sha256(original).hexdigest() == source['original_sha256'] == LOOKUP_SCHED_SHA256,
                'Wrong original async Scheduler')
        require(hashlib.sha256(patch_async_scheduler(original).encode()).hexdigest() == source['modified_sha256'],
                'Gate Scheduler differs')
    path = Path(__file__).resolve().parents[1] / 'results/artifacts/decode_lookup_20261118/lookup_workload.json'
    workload = json.loads(z.read('workload.json'))
    require(workload == lookup_workload(path, report['smoke']), 'Wrong frozen workload')
    commands, baseline, groups, diagnostics = {}, {}, {}, {}
    for arm in ('A1', 'B', 'A2'):
        command = json.loads(z.read(f'{arm}/command.json'))
        require(('--speculative-config' in command) == (gated or arm == 'B'), f'{arm}: wrong speculation flag')
        if gated or arm == 'B':
            i = command.index('--speculative-config')
            require(json.loads(command[i + 1]) == settings, 'Wrong candidate command')
            del command[i:i + 2]
        if gated:
            require((b'LOOKUP_GATE_MODULE ' in z.read(f'{arm}/server.log')) == (arm == 'B'),
                    f'{arm}: gate overlay provenance')
        for flag in ('--port', '--profiler-config'):
            command[command.index(flag) + 1] = '<arm-specific>'
        commands[arm] = command
        groups[arm] = {}
        for group, expected in workload.items():
            item = json.loads(z.read(f'{arm}/{group}.json'))
            rows = item.pop('requests')
            for row, request in zip(rows, expected, strict=True):
                require(all(row[k] == v for k, v in request.items()), f'{arm}/{group}: different prompt')
                require(row['finish_reason'] == 'length' and row['usage']['completion_tokens'] == 64
                        and row['usage']['prompt_tokens'] == len(request['prompt'])
                        and len(row['output_token_ids']) == sum(c['tokens'] for c in row['chunks']) == 64,
                        f'{arm}/{group}: incorrect token counts')
            ids = [r['output_token_ids'] for r in rows]
            reference = baseline.setdefault(group, ids)
            mismatches = {str(i): p for i, (a, b) in enumerate(zip(reference, ids, strict=True))
                          if (p := first_difference(a, b)) is not None}
            before = spec_counts(z.read(f'{arm}/{group}-before.prom'))
            after = spec_counts(z.read(f'{arm}/{group}-after.prom'))
            counters = {name: after[name] - before[name] for name in before}
            require(0 <= counters['num_accepted_tokens'] <= counters['num_draft_tokens']
                    and 0 <= counters['num_drafts'] <= counters['num_draft_tokens'], f'{arm}/{group}: counters')
            require(gated or arm == 'B' or not any(counters.values()), f'{arm}/{group}: unexpected speculation')
            recalculated = dict(summary=summary(rows, item['summary']['duration_ms']), counters=counters,
                                first_mismatch_token=mismatches)
            require(recalculated == item == trial['arms'][arm][group], f'{arm}/{group}: report mismatch')
            groups[arm][group] = recalculated
        for trace_type in ('', '-general') if gated else ('',):
            traces = json.loads(z.read(f'{arm}/trace{trace_type}-files.json'))
            rank0 = [name for name in traces if name.startswith('trace/rank0.')]
            require(len(rank0) == 1, f'{arm}: missing GPU trace')
            events = read_json(z.read(f'{arm}/{rank0[0]}'))['traceEvents']
            diagnostics[arm + trace_type] = dict(graph_launches=sum(e.get('name') == 'cudaGraphLaunch' for e in events),
                ngram_kernels=dict(Counter(e['name'] for e in events if e.get('cat') == 'kernel' and '_ngram_' in e['name'])),
                steps=gpu_step_spans(events))
            if gated:
                graph_kernels = sorted(e['ts'] for e in events if e.get('cat') == 'kernel' and e['args'].get('graph id', 0))
                by_width = Counter()
                for step in events:
                    if step.get('cat') != 'gpu_user_annotation' or not re.fullmatch(
                        r'execute_context_0\(0\)_generation_1\(\d+\)', step['name']
                    ):
                        continue
                    index = bisect_left(graph_kernels, step['ts'])
                    if index < len(graph_kernels) and graph_kernels[index] < step['ts'] + step['dur']:
                        by_width[step['name']] += 1
                diagnostics[arm + trace_type]['graph_replay_steps_by_annotation'] = dict(by_width)
    require(commands['A1'] == commands['B'] == commands['A2'], 'Server flags differ beyond speculation')
    require(groups['B']['repetition_control']['counters']['num_accepted_tokens'] > 0
            and trial['active_on_repetition_control'], 'Candidate was not active on repetition control')
    identical = not any(g['first_mismatch_token'] for arm in groups.values() for g in arm.values())
    require(identical == trial['outputs_identical'] == (report['status'] == 'PASS'), 'Token verdict differs')
    result = dict(status='PASS', capture_status=report['status'], files_verified=files_verified,
                  smoke=report['smoke'], groups=groups, diagnostics=diagnostics, outputs_identical=identical)
    if gated and not report['smoke']:
        plain_path = path.parents[1] / 'serving_decode_lookup_20261119/evidence.zip'
        with zipfile.ZipFile(plain_path) as plain:
            compared = {}
            for group, requests in workload.items():
                original_rows = json.loads(plain.read(f'A1/{group}.json'))['requests']
                gated_rows = json.loads(z.read(f'B/{group}.json'))['requests']
                require([r['prompt'] for r in original_rows] == [r['prompt'] for r in requests],
                        f'{group}: plain baseline workload changed')
                compared[group] = {i: mismatch for i, (a, b) in enumerate(zip(original_rows, gated_rows, strict=True))
                                   if (mismatch := first_difference(a['output_token_ids'], b['output_token_ids'])) is not None}
        result['gate_vs_prior_plain_first_mismatches'] = compared
    return result


def audit(archive):
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read('manifest.json'))
        names = z.namelist()
        require(len(names) == len(set(names)) and set(names) == set(manifest) | {'manifest.json'}, 'Unexpected archive members')
        for name, sha in manifest.items():
            require(hashlib.sha256(z.read(name)).hexdigest() == sha, f'Hash mismatch: {name}')
        report = json.loads(z.read('report.json'))
        require(report['status'] == 'PASS' or
                (('decode_lookup' in report or 'decode_lookup_gate' in report) and report['status'] == 'TOKEN_MISMATCH'),
                'Capture did not finish successfully')
        require(report['commit'] == COMMIT and report['baseline_source_sha256'] == BASE_SOURCE_SHA256,
                'Source is not the recorded baseline')
        if 'decode_drift' in report:
            return audit_decode_drift(z, report, len(manifest))
        if 'fixed_rate' in report:
            return audit_fixed_rate(z, report, len(manifest))
        if 'fixed_rate_drift' in report:
            return audit_fixed_rate_drift(z, report, len(manifest))
        if 'decode_gap_comparison' in report:
            return audit_decode_gaps(z, report, len(manifest))
        if 'greedy_sampler' in report:
            return audit_greedy_sampler(z, report, len(manifest))
        if 'decode_lookup' in report or 'decode_lookup_gate' in report:
            return audit_decode_lookup(z, report, len(manifest))
        if 'chunk_cap' in report:
            return audit_chunk_cap(z, report, len(manifest))
        if 'injection_probe' in report:
            return audit_injection(z, report, len(manifest))
        repetitions, count = (1, 4) if report['smoke'] else (3, 16)
        require(set(report['benchmark_cases']) == {f'bench-{i}-{case}' for i in range(repetitions) for case in WORKLOADS},
                'Incomplete benchmark matrix')
        data = {}
        for tag in report['benchmark_cases']:
            item = json.loads(z.read(tag + '.json'))
            rows = item['requests']
            _, repeat, expected_case = tag.split('-', 2)
            require(item['case'] == expected_case and item['seed'] == 20261115 + int(repeat), tag)
            require(len(rows) == count and item['concurrency_limit'] == WORKLOADS[item['case']][0], tag)
            for row, expected in zip(rows, make_requests(item['case'], count, item['seed'])):
                require(all(row[k] == v for k, v in expected.items()), f'{tag}: workload drift')
                require(len(row['output_token_ids']) == row['output_length'] and row['finish_reason'] == 'length', tag)
                require(sum(c['tokens'] for c in row['chunks']) == row['output_length'], tag)
                require(row['usage']['prompt_tokens'] == len(row['prompt']) and
                        row['usage']['completion_tokens'] == row['output_length'], tag)
                times = [c['ms'] for c in row['chunks']]
                require(times == sorted(times) and 0 < times[0] <= times[-1] <= row['e2e_ms'], tag)
            recomputed = summary(rows, item['summary']['duration_ms'])
            require(recomputed == item['summary'], f'{tag}: metrics differ')
            shapes = summarize_shapes(rows, item['summary']['duration_ms'])
            require(shapes == item['by_shape'], f'{tag}: shape metrics differ')
            data[tag] = dict(client=recomputed, by_shape=shapes, server_phase=phase_means(
                z.read(tag + '-before.prom').decode(), z.read(tag + '-after.prom').decode()),
                stream_gap_overlap=compare_stream_gaps(rows))
        profile_workloads = {case: compare_stream_gaps(json.loads(z.read(f'profile-{case}.json'))['requests'])
                             for case in report['profile_cases']}
        expected_profiles = {'prefill_c1'} if report['smoke'] else {'prefill_c1', 'decode_c1', 'mixed_c4'}
        require(set(report['profile_cases']) == expected_profiles, 'Incomplete diagnostic matrix')
        profiles = {case: {name: analyze_trace(read_json(z.read(name))['traceEvents']) for name in files}
                    for case, files in report['profile_cases'].items()}
        for case, files in profiles.items():
            require(any(trace['status'] == 'ok' for trace in files.values()), f'{case}: no GPU activity')
        return dict(status='PASS', smoke=report['smoke'], files_verified=len(manifest),
                    benchmark=data, diagnostic_client_gaps=profile_workloads, diagnostic_traces=profiles)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--archive', type=Path)
    group.add_argument('--trace', type=Path)
    parser.add_argument('--member', help='Analyze one trace member in an older evidence ZIP.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.archive and args.member:
        with zipfile.ZipFile(args.archive) as z:
            result = analyze_trace(read_json(z.read(args.member))['traceEvents'])
    elif args.trace:
        result = analyze_trace(read_json(args.trace.read_bytes())['traceEvents'])
    else:
        result = audit(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(args.output)
