"""T4 A/B/A for built-in n-gram verification under three separate workloads."""

import json
import time

from bench_serving_stream import make_requests, send_request, summary


SPEC_CONFIG = dict(method='ngram', prompt_lookup_min=2, prompt_lookup_max=5, num_speculative_tokens=2)
GATE_SPEC_CONFIG = dict(SPEC_CONFIG, num_speculative_tokens_per_batch_size=[[1, 1, 2], [2, 8, 0]])
METRICS = ('num_drafts', 'num_draft_tokens', 'num_accepted_tokens')


def spec_counts(data):
    metric_names = {f'vllm:spec_decode_{name}_total': name for name in METRICS}
    counts = dict.fromkeys(METRICS, 0.0)
    for line in data.decode().splitlines():
        fields = line.split()
        if fields:
            name = metric_names.get(fields[0].split('{', 1)[0])
            if name is not None:
                counts[name] += float(fields[1])
    return counts


def workload(path, smoke):
    rows = json.loads(path.read_text(encoding='utf-8'))
    groups = {'historical_random_prompt': make_requests('decode_c1', 1 if smoke else 24, 20261119)}
    for group in ('general', 'repetition_control'):
        prompts = [row['prompt'] for row in rows if row['group'] == group]
        groups[group] = [dict(index=index, prompt=prompt, output_length=64)
                         for index, prompt in enumerate(prompts[:1] if smoke else prompts * 2)]
    if any(not requests for requests in groups.values()):
        raise ValueError('Every lookup workload must have at least one request')
    return groups


def first_difference(reference, candidate):
    return next((index for index, (a, b) in enumerate(zip(reference, candidate), 1) if a != b), None)


def run_lookup_comparison(directory, port, path, smoke, gate_overlay=None):
    from run_serving_stage1 import capture, save_json, server_call, serving, serving_command

    groups = workload(path, smoke)
    save_json(directory / 'workload.json', groups)
    report = {}
    original_tokens = {}
    for arm in ('A1', 'B', 'A2'):
        arm_dir = directory / arm
        arm_dir.mkdir()
        command = serving_command(arm_dir, port)
        if gate_overlay:
            command.extend(['--speculative-config', json.dumps(GATE_SPEC_CONFIG), '--async-scheduling'])
        elif arm == 'B':
            command.extend(['--speculative-config', json.dumps(SPEC_CONFIG)])
        save_json(arm_dir / 'command.json', command)
        print('LOOKUP_ARM', arm, flush=True)
        overlay = gate_overlay if arm == 'B' else None
        with serving(arm_dir, port, command, python_overlay=overlay, overlay_marker='LOOKUP_GATE_MODULE'):
            for name, requests in groups.items():
                for request in requests[:min(2, len(requests))]:
                    send_request(request, port, f'{arm}-warm-{name}', time.perf_counter_ns())
            arm_report = {}
            for name, requests in groups.items():
                before = server_call(port, 'GET', '/metrics', 10)
                start = time.perf_counter_ns()
                rows = [send_request(request, port, f'{arm}-{name}', start) for request in requests]
                duration_ms = (time.perf_counter_ns() - start) / 1e6
                after = server_call(port, 'GET', '/metrics', 10)
                (arm_dir / f'{name}-before.prom').write_bytes(before)
                (arm_dir / f'{name}-after.prom').write_bytes(after)
                base, current = spec_counts(before), spec_counts(after)
                counters = {metric: current[metric] - base[metric] for metric in METRICS}
                ids = [row['output_token_ids'] for row in rows]
                reference = original_tokens.setdefault(name, ids)
                mismatches = {index: offset for index, (expected, actual) in enumerate(zip(reference, ids))
                              if (offset := first_difference(expected, actual)) is not None}
                outcome = dict(summary=summary(rows, duration_ms), counters=counters,
                               first_mismatch_token=mismatches)
                save_json(arm_dir / f'{name}.json', dict(outcome, requests=rows))
                print('LOOKUP_RESULT', arm, name, json.dumps(outcome), flush=True)
                arm_report[name] = outcome
            report[arm] = arm_report
            # Capture separately from timing to check the actual Graph/verification path.
            request = groups['repetition_control'][0]
            trace_paths = capture(port, arm_dir / 'trace', lambda: save_json(
                arm_dir / 'profile.json', send_request(request, port, f'{arm}-profile', time.perf_counter_ns())))
            save_json(arm_dir / 'trace-files.json', [p.relative_to(arm_dir).as_posix() for p in trace_paths])
            if gate_overlay:
                request = groups['general'][1 if not smoke else 0]
                general_trace = capture(port, arm_dir / 'trace', lambda: save_json(
                    arm_dir / 'profile-general.json', send_request(request, port, f'{arm}-general-profile',
                                                                  time.perf_counter_ns())))
                save_json(arm_dir / 'trace-general-files.json',
                          [p.relative_to(arm_dir).as_posix() for p in general_trace])
                if not smoke:
                    scores = {}
                    for index in (1, 7):
                        try:
                            scores[index] = send_request(groups['general'][index], port, f'{arm}-scores',
                                                         time.perf_counter_ns(), top_logprobs=8)
                        except RuntimeError as error:
                            scores[index] = dict(error=str(error))
                    save_json(arm_dir / 'diagnostic-scores.json', scores)
    active = report['B']['repetition_control']['counters']['num_accepted_tokens'] > 0
    outputs_identical = all(not group['first_mismatch_token'] for arm in report.values() for group in arm.values())
    return dict(spec_config=GATE_SPEC_CONFIG if gate_overlay else SPEC_CONFIG,
                active_on_repetition_control=active, outputs_identical=outputs_identical,
                arms=report)
