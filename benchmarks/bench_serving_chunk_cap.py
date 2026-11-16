"""Measure the cost and benefit of a static long-prefill cap."""

import json
import statistics

from bench_serving_injection import LONG_TOKENS, align_trace, long_requests, run_trial

ARMS = (('A1', 0), ('B', 512), ('A2', 0))
TRIAL_SEED = 20261116


def trial_metrics(trial):
    shorts = trial['requests']
    longs = long_requests(trial)
    rows = [*shorts, *longs]
    finish = max(row['started_ms'] + row['e2e_ms'] for row in rows)
    output_tokens = sum(len(row['output_token_ids']) for row in rows)
    result = dict(short_max_gap_ms=statistics.median(w['max_gap_ms'] for w in trial['windows']),
                short_tpot_ms=statistics.median((r['chunks'][-1]['ms'] - r['chunks'][0]['ms']) /
                                                (len(r['output_token_ids']) - 1) for r in shorts),
                long_ttft_ms=statistics.median(r['chunks'][0]['ms'] for r in longs),
                wave_output_tokens_per_s=1000 * output_tokens / finish)
    if len(longs) > 1:
        result['long_max_ttft_ms'] = max(r['chunks'][0]['ms'] for r in longs)
    return result


def chunk_alignment(trial, trace, cap):
    alignment = align_trace(trial, trace)
    chunks = sorted((step for step in alignment['steps'] if step['context_tokens'] and
                     step['start_ms'] >= alignment['injected_send_ms'] - 2 and
                     step['end_ms'] <= alignment['injected_first_token_ms'] + 2),
                    key=lambda step: step['start_ms'])
    count = len(long_requests(trial))
    verified = (alignment['clock_ok'] and sum(step['context_tokens'] for step in chunks) == LONG_TOKENS * count and
                all(step['context_tokens'] <= (cap or LONG_TOKENS) * step.get('context_requests', 1)
                    for step in chunks) and
                any(step['decode_tokens'] > 0 for step in chunks))
    return dict(status='aligned' if verified else 'inconclusive', clock_ok=alignment['clock_ok'],
                injection_window_ms=[alignment['injected_send_ms'], alignment['injected_first_token_ms']],
                chunks=chunks)


def observe_arm(port, trials, directory, save_json, allow_coalesced=False, long_count=1):
    for index in range(2):
        run_trial(port, TRIAL_SEED - 2 + index, f'warm-chunk-{index}', True, allow_coalesced, long_count)
    timings = []
    for index in range(trials):
        row = run_trial(port, TRIAL_SEED + index, f'chunk-{index}', True, allow_coalesced, long_count)
        save_json(directory / f'trial-{index}.json', row)
        timings.append(trial_metrics(row))
    return timings


def compare_arms(directory, timings):
    rows = {arm: {metric: statistics.median(t[metric] for t in timings[arm])
                  for metric in timings[arm][0]} for arm, _ in ARMS}
    lower = {}
    for metric in rows['A1']:
        values = zip(*(timings[arm] for arm, _ in ARMS), strict=True)
        lower[metric] = statistics.median(b[metric] - statistics.mean((a[metric], c[metric]))
                                          for a, b, c in values)
    matching = {arm: {'short': 0, 'long': 0} for arm in ('B', 'A2')}
    for index in range(len(timings['A1'])):
        trials = {arm: json.loads((directory / arm / f'trial-{index}.json').read_text(encoding='utf-8'))
                  for arm, _ in ARMS}
        baseline = trials['A1']
        for arm, counts in matching.items():
            other = trials[arm]
            for a, b in zip(baseline['requests'], other['requests'], strict=True):
                if a['prompt'] != b['prompt']:
                    raise RuntimeError('Short request workload drifted across arms')
                counts['short'] += a['output_token_ids'] == b['output_token_ids']
            for a, b in zip(long_requests(baseline), long_requests(other), strict=True):
                if a['prompt'] != b['prompt']:
                    raise RuntimeError('Long request workload drifted across arms')
                counts['long'] += a['output_token_ids'] == b['output_token_ids']
    return dict(trials_per_arm=len(timings['A1']), medians=rows, matched_delta_b_minus_a=lower,
                exact_token_matches_vs_a1=matching)
