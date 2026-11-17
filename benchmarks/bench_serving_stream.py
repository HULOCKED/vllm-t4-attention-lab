"""Fixed-token streaming workloads for an already running vLLM server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
import random
import re
import statistics
import time


MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
WORKLOADS = {
    'prefill_c1': (1, [(1536, 1)]),
    'decode_c1': (1, [(128, 64)]),
    'decode_c4': (4, [(128, 64)]),
    'mixed_c4': (4, [(1536, 1), (128, 64), (128, 64), (128, 64)]),
}


def make_requests(case, count, seed):
    _, shapes = WORKLOADS[case]
    rng = random.Random(seed)
    return [dict(index=i, prompt=[rng.randrange(1000, 20000) for _ in range(shapes[i % len(shapes)][0])],
                 output_length=shapes[i % len(shapes)][1]) for i in range(count)]


def read_completion(response, start_ns, on_tokens=None, capture_logprobs=False):
    usage, finished, done = None, None, False
    token_ids, chunks = [], []
    token_scores = []
    for raw_line in response:
        if not raw_line.startswith(b'data:'):
            continue
        elapsed = (time.perf_counter_ns() - start_ns) / 1e6
        value = raw_line[5:].strip()
        if value == b'[DONE]':
            done = True
            break
        event = json.loads(value)
        if event.get('error'):
            raise RuntimeError(f'Stream error: {event["error"]}')
        if event.get('usage') is not None:
            usage = event['usage']
        for choice in event.get('choices', []):
            ids = choice.get('token_ids') or []
            if ids:
                chunks.append(dict(ms=elapsed, tokens=len(ids)))
                token_ids.extend(ids)
                if capture_logprobs:
                    scores = (choice.get('logprobs') or {}).get('top_logprobs') or []
                    if len(scores) != len(ids):
                        raise RuntimeError('Missing per-token logprobs in the response')
                    token_scores.extend(scores)
                if on_tokens is not None:
                    on_tokens(len(token_ids), elapsed)
            if choice.get('finish_reason') is not None:
                finished = choice['finish_reason']
    if not done or not usage or not chunks or finished != 'length':
        raise RuntimeError(f'Incomplete stream: done={done}, usage={usage}, finish={finished}')
    result = dict(usage=usage, chunks=chunks, output_token_ids=token_ids, finish_reason=finished)
    if capture_logprobs:
        result['top_logprobs'] = token_scores
    return result


def percentiles(values):
    if not values:
        return None
    values = sorted(values)
    position = 0.95 * (len(values) - 1)
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return dict(p50=statistics.median(values),
                p95=values[low] + (values[high] - values[low]) * (position - low))


def phase_means(before, after):
    def aggregate(data, metric):
        values = []
        for suffix in ('sum', 'count'):
            pattern = rf'^vllm:{metric}_{suffix}(?:\{{[^\n]*\}})?\s+([^\s]+)'
            entries = re.findall(pattern, data, flags=re.M)
            values.append(sum(map(float, entries)) if entries else None)
        return values

    result = {}
    for metric in ('request_queue_time_seconds', 'request_prefill_time_seconds', 'request_decode_time_seconds'):
        a, b = aggregate(before, metric), aggregate(after, metric)
        if None in a + b or b[1] <= a[1] or b[0] < a[0]:
            result[metric] = None
        else:
            count = b[1] - a[1]
            result[metric] = dict(observations=count, mean_ms=1000 * (b[0] - a[0]) / count)
    return result


def summary(rows, duration_ms):
    ttfts = [row['chunks'][0]['ms'] for row in rows]
    tpots = [(row['chunks'][-1]['ms'] - row['chunks'][0]['ms']) / (len(row['output_token_ids']) - 1)
             for row in rows if len(row['output_token_ids']) > 1]
    gaps = [b['ms'] - a['ms'] for row in rows for a, b in zip(row['chunks'], row['chunks'][1:])]
    return dict(requests=len(rows), duration_ms=duration_ms,
                req_s=1000 * len(rows) / duration_ms,
                output_tok_s=1000 * sum(len(row['output_token_ids']) for row in rows) / duration_ms,
                ttft_ms=percentiles(ttfts), tpot_ms=percentiles(tpots),
                stream_gap_ms=percentiles(gaps), e2e_ms=percentiles([r['e2e_ms'] for r in rows]),
                multi_token_chunks=sum(c['tokens'] > 1 for row in rows for c in row['chunks']))


def summarize_shapes(rows, duration_ms):
    groups = {}
    for row in rows:
        groups.setdefault(f'{len(row["prompt"])}in_{row["output_length"]}out', []).append(row)
    return {key: {name: value for name, value in summary(group, duration_ms).items()
                  if name in ('requests', 'ttft_ms', 'tpot_ms', 'stream_gap_ms', 'e2e_ms')}
            for key, group in groups.items()}


def send_request(request, port, request_prefix, started, on_tokens=None, top_logprobs=0):
    request_id = f'{request_prefix}-{request["index"]}'
    payload = dict(model=MODEL, prompt=request['prompt'], max_tokens=request['output_length'],
                   temperature=0, seed=0, ignore_eos=True, add_special_tokens=False,
                   return_token_ids=True, stream=True, request_id=request_id,
                   stream_options=dict(include_usage=True))
    if top_logprobs:
        payload.update(logprobs=top_logprobs, return_tokens_as_token_ids=True)
    encoded = json.dumps(payload)
    connection = HTTPConnection('127.0.0.1', port, timeout=180)
    start = time.perf_counter_ns()
    try:
        connection.request('POST', '/v1/completions', encoded, {'Content-Type': 'application/json'})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f'{request_id}: HTTP {response.status} {response.read(1500)!r}')
        row = read_completion(response, start, on_tokens, capture_logprobs=bool(top_logprobs))
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    finally:
        connection.close()
    usage = row['usage']
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    if (usage['prompt_tokens'], usage['completion_tokens'], len(row['output_token_ids'])) != (
            len(request['prompt']), request['output_length'], request['output_length']) or cached not in (None, 0):
        raise RuntimeError(f'{request_id}: unexpected token counts/cache hits: {usage}')
    return dict(row, **request, request_id=request_id,
                started_ms=(start - started) / 1e6, e2e_ms=elapsed_ms)

def run(case, count, seed, port, request_prefix):
    concurrency, _ = WORKLOADS[case]
    requests = make_requests(case, count, seed)
    started = time.perf_counter_ns()

    def send(request):
        return send_request(request, port, request_prefix, started)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(send, requests))
    duration = (time.perf_counter_ns() - started) / 1e6
    return dict(case=case, seed=seed, concurrency_limit=concurrency, requests=rows,
                summary=summary(rows, duration), by_shape=summarize_shapes(rows, duration))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=WORKLOADS, required=True)
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--seed', type=int, default=20261115)
    parser.add_argument('--port', type=int, default=8015)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error('--count must be positive')
    report = run(args.case, args.count, args.seed, args.port, args.case)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report['summary'], indent=2))
