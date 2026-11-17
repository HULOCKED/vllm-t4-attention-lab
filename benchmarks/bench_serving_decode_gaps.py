"""Measure GPU event gaps in the single-request Decode steps of a Kineto trace."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import gzip
import json

from bench_serving_stream import percentiles

ARMS = (('A1', 'FULL_AND_PIECEWISE'), ('B', 'NONE'), ('A2', 'FULL_AND_PIECEWISE'))
SEED = 20261119
STEP = 'execute_context_0(0)_generation_1(1)'


def interval_gaps(intervals, start, end):
    cursor = start
    gaps = []
    for left, right in intervals:
        if left > cursor:
            gaps.append((cursor, left))
        cursor = max(cursor, right)
    if cursor < end:
        gaps.append((cursor, end))
    return gaps


def gap_width(gaps, start, end):
    return sum(max(0, min(right, end) - max(left, start)) for left, right in gaps)


def decode_timeline(events, graph_enabled):
    full = [e for e in events if e.get('ph') == 'X' and e.get('dur', 0) > 0]
    gpu = sorted((e for e in full if e['cat'] in ('kernel', 'gpu_memcpy', 'gpu_memset')),
                 key=lambda e: e['ts'])
    steps = sorted((e for e in full if e['cat'] == 'gpu_user_annotation' and e['name'] == STEP),
                   key=lambda e: e['ts'])
    if len(steps) != 63 or not gpu:
        raise ValueError(f'Expected 63 single-sequence Decode steps, got {len(steps)}')

    host = [e for e in full if e['cat'] in ('cuda_runtime', 'cuda_driver') and 'launch' in e['name'].lower()]
    launches = defaultdict(list)
    for event in host:
        launches[event.get('args', {}).get('correlation')].append(event)
    begins = [event['ts'] for event in gpu]
    all_gaps = interval_gaps([(e['ts'], e['ts'] + e['dur']) for e in gpu], begins[0],
                             max(e['ts'] + e['dur'] for e in gpu))
    data = []
    for step in steps:
        start, end = step['ts'], step['ts'] + step['dur']
        kernels = [e for e in gpu[bisect_left(begins, start):bisect_left(begins, end)] if e['cat'] == 'kernel']
        if not kernels:
            raise ValueError('Decode step has no kernel events')
        graphs = [e for e in kernels if e['args'].get('graph id', 0)]
        row = dict(span_us=step['dur'], gap_us=gap_width(all_gaps, start, end), kernels=len(kernels),
                   graph_kernels=len(graphs))
        if graphs:
            correlations = {e['args']['correlation'] for e in graphs}
            if len(correlations) != 1:
                raise ValueError('Expected one graph replay per Decode step')
            api = [e for e in launches[next(iter(correlations))] if e['name'] == 'cudaGraphLaunch']
            if len(api) != 1:
                raise ValueError('Cannot correlate graph replay with host launch')
            first = graphs[0]['ts']
            last = max(e['ts'] + e['dur'] for e in graphs)
            submit = api[0]['ts']
            if submit > first or last > end + 0.01:
                raise ValueError('Graph event lies outside its expected interval')
            row.update(graph_launch_host_us=api[0]['dur'], graph_launch_to_first_us=first - submit,
                       gap_before_graph_submit_us=gap_width(all_gaps, start, min(submit, end)),
                       gap_graph_submit_to_first_us=gap_width(all_gaps, max(start, submit), first),
                       gap_between_graph_kernels_us=gap_width(all_gaps, first, last),
                       gap_after_graph_us=gap_width(all_gaps, last, end))
        else:
            correlations = {e['args'].get('correlation') for e in kernels}
            row['matched_host_launches'] = sum(len(launches[key]) for key in correlations if key is not None)
        data.append(row)

    replay_steps = sum(bool(r['graph_kernels']) for r in data)
    if replay_steps != (len(steps) if graph_enabled else 0):
        raise ValueError(f'Unexpected CUDA Graph replay coverage {replay_steps}/{len(steps)}')
    return dict(decode_steps=len(steps), graph_replay_steps=replay_steps,
                per_step={key: percentiles([row[key] for row in data]) for key in data[0]},
                sums={key: sum(row[key] for row in data) for key in data[0]},
                between_decode_steps_gap_us=sum(gap_width(all_gaps, a['ts'] + a['dur'], b['ts'])
                                                for a, b in zip(steps, steps[1:])), steps=data)


def read_decode_timeline(trace_path, graph_enabled):
    with gzip.open(trace_path, 'rt') as source:
        trace = json.load(source)
    return decode_timeline(trace['traceEvents'], graph_enabled)


def graph_off_gap_split(events):
    """Split Decode gaps using the CUDA API linked to the next GPU activity."""
    full = [e for e in events if e.get('ph') == 'X' and e.get('dur', 0) > 0]
    gpu = sorted((e for e in full if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')),
                 key=lambda e: e['ts'])
    gpu_start = [e['ts'] for e in gpu]
    steps = [(e['ts'], e['ts'] + e['dur']) for e in full
             if e.get('cat') == 'gpu_user_annotation' and e['name'] == STEP]
    host = defaultdict(list)
    for event in full:
        if (event.get('cat') in ('cuda_runtime', 'cuda_driver') and
                any(op in event['name'].lower() for op in ('launch', 'memcpy', 'memset'))):
            correlation = event.get('args', {}).get('correlation')
            if correlation:
                host[correlation].append(event['ts'])
    gaps = interval_gaps([(e['ts'], e['ts'] + e['dur']) for e in gpu], gpu_start[0],
                         max(e['ts'] + e['dur'] for e in gpu))
    before_api = after_api = unmatched = 0.0
    for left, right in gaps:
        if not any(min(right, end) > max(left, start) for start, end in steps):
            continue
        i = bisect_left(gpu_start, right)
        correlation = gpu[i].get('args', {}).get('correlation')
        candidates = host[correlation]
        valid = bisect_right(gpu_start, right) == i + 1 and len(candidates) == 1 and candidates[0] <= right
        for start, end in steps:
            a, b = max(start, left), min(end, right)
            if a >= b:
                continue
            if not valid:
                unmatched += b - a
                continue
            split = min(b, max(a, candidates[0]))
            before_api += split - a
            after_api += b - split
    return dict(before_next_cuda_api_us=before_api, after_next_cuda_api_entry_us=after_api,
                unresolved_us=unmatched)
