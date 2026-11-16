"""Matched Decode trials with and without a long prompt injected mid-stream."""

from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from itertools import accumulate
import random
import re
import statistics
from threading import Barrier, Condition
import time

from bench_serving_stream import make_requests, send_request

GATE_TOKENS = 8
WINDOW_TOKENS = 16
LONG_TOKENS = 1536
STEP = re.compile(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)')


def clock_sample():
    before = time.perf_counter_ns()
    epoch = time.time_ns()
    after = time.perf_counter_ns()
    return (before + after) // 2, epoch, after - before


def long_requests(trial):
    if trial['injected'] is None:
        return []
    return [trial['injected'], *trial.get('additional_injected', ())]


def run_trial(port, seed, tag, inject, allow_coalesced=False, long_count=1):
    shorts = make_requests('decode_c4', 3, seed)
    longs = [dict(request, index=3 + i)
             for i, request in enumerate(make_requests('prefill_c1', long_count, seed ^ 0x271A))]
    origin, epoch, uncertainty = clock_sample()
    condition = Condition()
    counts = [0] * len(shorts)
    ended = set()

    def run_short(request):
        index = request['index']

        def update(count, _elapsed):
            if count == GATE_TOKENS or (counts[index] < GATE_TOKENS < count):
                with condition:
                    counts[index] = count
                    condition.notify_all()

        try:
            return send_request(request, port, tag, origin, on_tokens=update)
        finally:
            with condition:
                ended.add(index)
                condition.notify_all()

    with ThreadPoolExecutor(max_workers=3 + (long_count if long_count > 1 else 0)) as pool:
        futures = [pool.submit(run_short, request) for request in shorts]
        with condition:
            ready = condition.wait_for(lambda: ended or min(counts) >= GATE_TOKENS, timeout=60)
            if not ready or ended:
                for future in futures:
                    if future.done():
                        future.result()
                raise RuntimeError(f'{tag}: could not reach Decode gate with three live streams')
            gate_ms = (time.perf_counter_ns() - origin) / 1e6
        injected = []
        if inject and long_count == 1:
            injected.append(send_request(longs[0], port, tag, origin))
        elif inject:
            barrier = Barrier(long_count, timeout=10)

            def send_long(request):
                barrier.wait()
                return send_request(request, port, tag, origin)

            injected = list(pool.map(send_long, longs))
        anchor = min((r['started_ms'] for r in injected), default=gate_ms)
        rows = [future.result() for future in futures]

    windows = []
    for row in rows:
        counts = list(accumulate(chunk['tokens'] for chunk in row['chunks']))
        if not allow_coalesced and len(counts) != counts[-1]:
            raise RuntimeError(f'{tag}: cannot locate individual tokens in a coalesced SSE event')
        times = [row['started_ms'] + chunk['ms'] for chunk in row['chunks']]
        left = bisect_right(times, anchor)
        tokens_at_anchor = counts[left - 1] if left else 0
        target = tokens_at_anchor + WINDOW_TOKENS
        if tokens_at_anchor < GATE_TOKENS or counts[-1] < target:
            raise RuntimeError(f'{tag}: anchor at token {tokens_at_anchor} leaves invalid comparison window')
        right = bisect_left(counts, target)
        largest = max(range(left - 1, right), key=lambda i: times[i+1] - times[i])
        windows.append(dict(index=row['index'], tokens_at_anchor=tokens_at_anchor,
                            max_gap_ms=times[largest+1] - times[largest],
                            gap_start_ms=times[largest], gap_end_ms=times[largest+1]))
    end, end_epoch, end_uncertainty = clock_sample()
    result = dict(seed=seed, gate_ms=gate_ms, anchor_ms=anchor, requests=rows, injected=injected[0] if injected else None,
                windows=windows, epoch_origin_ns=epoch,
                clock_drift_ns=(end_epoch - end) - (epoch - origin),
                clock_sample_width_ns=max(uncertainty, end_uncertainty))
    if long_count > 1:
        result['additional_injected'] = injected[1:]
    return result


def align_trace(trial, path):
    with gzip.open(path, 'rt') as reader:
        trace = json.load(reader)
    origin = trial['epoch_origin_ns']
    offset = trace['baseTimeNanoseconds'] - origin
    longs = long_requests(trial)
    start = min(r['started_ms'] for r in longs)
    finish = max(r['started_ms'] + r['chunks'][0]['ms'] for r in longs)
    steps = []
    for event in trace['traceEvents']:
        category = event.get('cat')
        if event.get('ph') != 'X' or category != 'gpu_user_annotation':
            continue
        label = STEP.fullmatch(event.get('name', ''))
        if label is None:
            continue
        t = (offset + event['ts'] * 1000) / 1e6  # Kineto timestamps are in microseconds.
        stop = t + event['dur'] / 1000
        if stop > start - 2 and t < finish + 2:
            step = dict(name=label[0], start_ms=t, end_ms=stop,
                              context_tokens=int(label[2]), decode_tokens=int(label[4]),
                              largest_gap_overlap_ms=[max(0, min(stop, w['gap_end_ms']) -
                                                          max(t, w['gap_start_ms']))
                                                      for w in trial['windows']])
            if len(longs) > 1:
                step['context_requests'] = int(label[1])
            steps.append(step)
    clock_ok = abs(trial['clock_drift_ns']) < 1_000_000 and trial['clock_sample_width_ns'] < 1_000_000
    long_steps = [step for step in steps if step['context_tokens'] == LONG_TOKENS and
                  step['start_ms'] >= start - 2 and step['end_ms'] <= finish + 2]
    return dict(status='aligned' if clock_ok and long_steps else 'inconclusive',
                clock_ok=clock_ok, injected_send_ms=start, injected_first_token_ms=finish,
                steps=steps, full_prompt_steps=long_steps)


def paired_trials(port, count, save_pair):
    rng = random.Random(20261116)
    effects = []
    for pair in range(count):
        seed = 20261116 + pair
        order = ['control', 'injected']
        rng.shuffle(order)
        arms = {arm: run_trial(port, seed, f'pair-{pair}-{arm}', arm == 'injected') for arm in order}
        effect = [b['max_gap_ms'] - a['max_gap_ms']
                  for a, b in zip(arms['control']['windows'], arms['injected']['windows'])]
        effects.append(statistics.median(effect))
        save_pair(pair, dict(order=order, arms=arms, paired_gap_delta_ms=effect))
    return dict(pairs=count, median_pair_effect_ms=statistics.median(effects),
                pair_effects_ms=effects)
