"""Replay a fixed short/long arrival schedule and retain every streamed request."""

from concurrent.futures import ThreadPoolExecutor
import time

from bench_serving_stream import make_requests, percentiles, send_request, summarize_shapes, summary

RATES = (6, 10)
REQUESTS_PER_RATE = 80
SEED = 20261117
DRIFT_RATE = 10
DRIFT_TARGET = 77
DRIFT_ORDINAL = 12
DRIFT_CANDIDATES = (11, 12)


def arrival_schedule(rate, count, seed):
    short = iter(make_requests('decode_c1', count, seed))
    long = iter(make_requests('prefill_c1', count, seed ^ 0x271A))
    rows = []
    for i in range(count):
        slot = i % 10
        prompt = next(long if slot in (4, 5) else short)
        planned = (i - int(slot == 5)) * 1000 / rate + int(slot == 5)
        rows.append(dict(prompt, index=i, planned_ms=planned))
    return rows


def fixed_rate_summary(rows, rate, queue_metrics):
    ends = [r['started_ms'] + r['e2e_ms'] for r in rows]
    end = max(ends)
    short = [r for r in rows if r['output_length'] > 1]
    longest = [max((b['ms'] - a['ms'] for a, b in zip(r['chunks'], r['chunks'][1:])), default=0.0)
               for r in short]
    offered_window = len(rows) * 1000 / rate
    events = [(row['started_ms'], 1) for row in rows] + [(finish, -1) for finish in ends]
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    result = summary(rows, end)
    result.update(by_shape=summarize_shapes(rows, end),
                  short_max_gap_ms=percentiles(longest),
                  send_lag_ms=percentiles([r['started_ms'] - r['planned_ms'] for r in rows]),
                  peak_inflight=peak,
                  finished_after_offer_window=sum(finish > offered_window for finish in ends),
                  queue=queue_metrics)
    return result


def replay_fixed_rate(port, rate, count, seed, tag, *, score_index=None):
    requests = arrival_schedule(rate, count, seed)
    started = time.perf_counter_ns()
    with ThreadPoolExecutor(max_workers=count) as pool:
        futures = []
        for request in requests:
            deadline_ns = started + round(request['planned_ms'] * 1e6)
            remaining = (deadline_ns - time.perf_counter_ns()) / 1e9
            if remaining > 0:
                time.sleep(remaining)
            futures.append(pool.submit(send_request, request, port, tag, started,
                                       top_logprobs=10 if request['index'] == score_index else 0))
        return [future.result() for future in futures]


def drift_target():
    return arrival_schedule(DRIFT_RATE, REQUESTS_PER_RATE, SEED + DRIFT_RATE)[DRIFT_TARGET]


def drift_observation(rows, step):
    row = rows[DRIFT_TARGET]
    if row['prompt'] != drift_target()['prompt'] or row['output_token_ids'][DRIFT_ORDINAL - 1] != step['token_id']:
        raise RuntimeError('Scheduler sample does not match the target SSE response')
    batch = step['num_scheduled_tokens']
    target = step['request_id']
    if batch.get(target) != 1 or step['total_num_scheduled_tokens'] != sum(batch.values()):
        raise RuntimeError('Unexpected Scheduler batch for target Decode step')
    scores = row.get('top_logprobs', [])
    named_scores = scores[DRIFT_ORDINAL - 1] if scores else {}
    candidates = {str(token): named_scores.get(f'token_id:{token}') for token in DRIFT_CANDIDATES}
    first, second = candidates.values()
    return dict(prefix=row['output_token_ids'][:DRIFT_ORDINAL - 1], token_id=step['token_id'],
                batch_size=len(batch), scheduled_tokens=sorted(batch.values()), row_index=step['row_index'],
                candidate_logprobs=candidates,
                logprob_11_minus_12=first - second if first is not None and second is not None else None)
