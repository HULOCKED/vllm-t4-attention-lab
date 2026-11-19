"""Replay prompt-lookup speculative decoding against saved greedy token IDs."""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile


def capture_workload(snapshot):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from bench_lm_head_screen import DECODE_PROMPTS

    repeated = (
        '下面是一段诗歌。请逐字重写一遍，不要加前言。\n' +
        '海上的星光落入窗前，远处的灯塔照亮航线。\n' * 6,
        'Copy every row exactly without an introduction:\n' +
        'service=worker, region=local, status=ready\n' * 8,
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa'
    ).eval().cuda()
    rows = []
    with torch.inference_mode():
        for index, prompt in enumerate(DECODE_PROMPTS + repeated):
            prompt_ids = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': prompt}], add_generation_prompt=True, return_tensors='pt'
            ).cuda()
            generated = model.generate(input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids),
                                       do_sample=False, temperature=1.0, top_p=1.0, top_k=50,
                                       min_new_tokens=64, max_new_tokens=64)
            rows.append(dict(prompt=prompt_ids[0].tolist(), output_token_ids=generated[0, prompt_ids.shape[1]:].tolist(),
                             group='general' if index < len(DECODE_PROMPTS) else 'repetition_control'))
    return rows


def propose(history, min_n, max_n, draft_limit, gpu=False, skip_miss=False):
    # V2 takes the rightmost match and fills missing draft slots with the last token.
    for length in range(min(max_n, len(history) - 1), min_n - 1, -1):
        suffix = history[-length:]
        starts = range(len(history) - length)
        for start in reversed(starts) if gpu else starts:
            if history[start:start + length] == suffix:
                end = start + length
                draft = history[end:end + draft_limit]
                return draft + ([history[-1]] * (draft_limit - len(draft)) if gpu else [])
    return [history[-1]] * draft_limit if history and gpu and not skip_miss else []


def replay(prompt, output, min_n, max_n, k, context_limit, gpu, skip_miss, committed_lag=None):
    if not prompt or len(output) < 2 or len(prompt) + len(output) > context_limit:
        raise ValueError('Replay requires a nonempty prompt and at least two in-context output tokens')
    emitted = 1  # Prefill produces the first token in both paths.
    passes = Counter()
    counts = Counter()
    if committed_lag is not None:
        from decode_lookup_gate import has_recent_pair_match

        committed_prefixes = [0]
        request = SimpleNamespace()
    while emitted < len(output):
        remaining = context_limit - len(prompt) - emitted
        admit = True
        if committed_lag is not None:
            committed_prefixes.append(emitted)
            known = committed_prefixes[max(0, len(committed_prefixes) - 1 - committed_lag)]
            request.all_token_ids = prompt + output[:known]
            admit = has_recent_pair_match(request)
        draft = propose(prompt + output[:emitted], min_n, max_n, min(k, remaining), gpu, skip_miss) if admit else []
        accepted = 0
        for guess, reference in zip(draft, output[emitted:]):
            if guess != reference:
                break
            accepted += 1
        passes[len(draft) + 1] += 1
        counts['drafted'] += len(draft)
        counts['accepted'] += accepted
        counts['proposed_steps'] += bool(draft)
        counts['zero_accept_steps'] += bool(draft) and accepted == 0
        # The verifier outputs the accepted prefix plus one target token, clipped at the output limit.
        emitted = min(len(output), emitted + accepted + 1)
    counts['serial_steps'] = len(output) - 1
    counts['verification_steps'] = sum(passes.values())
    counts['projection_rows'] = sum(rows * calls for rows, calls in passes.items())
    return counts, passes


def load_rows(archive, member, extra):
    if archive is None:
        return json.loads(extra.read_text(encoding='utf-8'))
    with ZipFile(archive) as source:
        return json.loads(source.read(member))['requests']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive', type=Path)
    source.add_argument('--workload', type=Path, help='JSON array of prompt and output token IDs')
    source.add_argument('--capture-snapshot', type=Path, help='Capture token IDs with a local Qwen snapshot')
    parser.add_argument('--member', default='A1/timing.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--context-limit', type=int, default=2048)
    parser.add_argument('--committed-history-lag', type=int, choices=(0, 1, 2),
                        help='Add the Scheduler gate replay with this many steps of lag')
    args = parser.parse_args()
    if args.capture_snapshot is not None:
        rows = capture_workload(args.capture_snapshot)
        args.output.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
        return
    rows = load_rows(args.archive, args.member, args.workload)
    if not rows:
        parser.error('empty replay input')
    scenarios = []
    configs = [('cpu_v1', 2), ('cpu_v1', 4), ('gpu_v2', 2), ('gpu_v2', 4), ('gpu_v2_skip_miss', 2)]
    if args.committed_history_lag is not None:
        configs.append(('gpu_v2_committed_gate', 2))
    for proposer, k in configs:
        total = Counter()
        passes = Counter()
        groups = {}
        per_request = []
        for row in rows:
            counts, histogram = replay(row['prompt'], row['output_token_ids'], 2, 5, k, args.context_limit,
                                       gpu=proposer != 'cpu_v1', skip_miss=proposer == 'gpu_v2_skip_miss',
                                       committed_lag=args.committed_history_lag if proposer == 'gpu_v2_committed_gate' else None)
            total.update(counts)
            passes.update(histogram)
            group = row.get('group', 'all')
            group_totals = groups.setdefault(group, Counter())
            group_totals.update(counts)
            group_totals['requests'] += 1
            per_request.append(dict(counts, group=group, row_histogram=dict(sorted(histogram.items()))))
        result = dict(proposer=proposer, k=k, min_n=2, max_n=5, requests=len(rows), totals=dict(total),
                      row_histogram=dict(sorted(passes.items())), groups=groups, per_request=per_request)
        scenarios.append(result)
        print(result['proposer'], k, dict(total), dict(sorted(passes.items())), flush=True)
    report = dict(source=str(args.archive or args.workload), member=args.member if args.archive else None,
                  context_limit=args.context_limit, scenarios=scenarios)
    if args.committed_history_lag is not None:
        report['committed_history_lag'] = args.committed_history_lag
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
