"""Replay the original prompts to investigate the first divergent token."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import random
import statistics
import time

from bench_serving_injection import STEP, clock_sample
from bench_serving_stream import make_requests, send_request

SEED = 20261121
TARGET = 2
CASES = ('solo', 'c3', 'c3_peer_lead')


def replay(port, case, scored, tag):
    requests = make_requests('decode_c4', 3, SEED)
    if case == 'solo':
        requests = [requests[TARGET]]
    start, epoch, uncertainty = clock_sample()

    def send(request):
        if case == 'c3_peer_lead' and request['index'] == TARGET:
            time.sleep(0.015)
        return send_request(request, port, tag, start, top_logprobs=5 if scored else 0)

    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        rows = list(pool.map(send, requests))
    end, end_epoch, end_uncertainty = clock_sample()
    return dict(case=case, scored=scored, requests=rows, epoch_origin_ns=epoch,
                clock_drift_ns=(end_epoch - end) - (epoch - start),
                clock_sample_width_ns=max(uncertainty, end_uncertainty))


def target_row(replay_result):
    return next(row for row in replay_result['requests'] if row['index'] == TARGET)


def describe(replays):
    result = {}
    for case in CASES:
        for scored in (False, True):
            rows = [target_row(t) for t in replays if t['case'] == case and t['scored'] == scored]
            prefixes = Counter(' '.join(map(str, r['output_token_ids'][:2])) for r in rows)
            margins = []
            for row in rows:
                if not scored or row['output_token_ids'][0] != 315:
                    continue
                scores = row['top_logprobs'][1]
                if 'token_id:220' in scores and 'token_id:279' in scores:
                    margins.append(scores['token_id:220'] - scores['token_id:279'])
            result[f'{case}-{"scored" if scored else "plain"}'] = dict(
                requests=len(rows), first_two_ids=dict(prefixes), joint_candidate_samples=len(margins),
                median_logprob_220_minus_279=statistics.median(margins) if margins else None,
                margin_range=[min(margins), max(margins)] if margins else None)
    return result


def early_steps(trial, trace_path):
    with gzip.open(trace_path, 'rt') as stream:
        trace = json.load(stream)
    offset = trace['baseTimeNanoseconds'] - trial['epoch_origin_ns']
    row = target_row(trial)
    count = 0
    for event in row['chunks']:
        count += event['tokens']
        if count >= 2:
            target_second_ms = row['started_ms'] + event['ms']
            break
    found = []
    for event in trace['traceEvents']:
        if event.get('cat') != 'gpu_user_annotation' or event.get('ph') != 'X':
            continue
        match = STEP.fullmatch(event.get('name', ''))
        if match is None:
            continue
        start_ms = (offset + event['ts'] * 1000) / 1e6
        if start_ms + event['dur'] / 1000 > 0 and start_ms <= target_second_ms + 2:
            found.append(dict(name=event['name'], start_ms=start_ms,
                              end_ms=start_ms + event['dur'] / 1000))
    return dict(clock_ok=abs(trial['clock_drift_ns']) < 1e6 and trial['clock_sample_width_ns'] < 1e6,
                token2_received_ms=target_second_ms, steps=sorted(found, key=lambda step: step['start_ms']))


def replay_matrix(port, count):
    rng = random.Random(SEED)
    runs = []
    for index in range(count):
        modes = [(case, scored) for case in CASES for scored in (False, True)]
        rng.shuffle(modes)
        for case, scored in modes:
            runs.append(replay(port, case, scored, f'drift-{index}-{case}-{scored}'))
    return runs
