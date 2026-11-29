"""Stress FP16 rounding when projecting only the last two LM-head candidates."""

import argparse
import json
from pathlib import Path

import torch

from bench_lm_head_screen import DECODE_PROMPTS, collect_decode_inputs, load_qwen_weight


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--batch-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=512, help='Perturbations per failing row')
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('samples must be positive')
    report = json.loads(args.batch_report.read_text(encoding='utf-8'))
    if report.get('certification') != 'absolute':
        raise ValueError('Expected a batch report with absolute-margin certification')
    audited = next(r['uncertified'] for r in report['results'] if r['batch'] == 2)
    steps, remainder = divmod(report['real_rows'], len(DECODE_PROMPTS))
    if steps < 1 or remainder:
        raise ValueError('Unexpected Decode sample count')

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.manual_seed(35879)
    rows, _ = collect_decode_inputs(args.snapshot, steps)
    rows = rows.reshape(len(DECODE_PROMPTS), steps, -1).transpose(0, 1).contiguous()
    rows = rows.view(-1, 2, rows.size(-1))
    weight = load_qwen_weight(args.snapshot / 'model.safetensors')
    results = []
    for case in audited:
        if case['possible_competitors'] != 1:
            continue
        row = case['row']
        pair = sorted((case['native_winner'], case['competitors'][0]['id']))
        indices = torch.tensor(pair, device=weight.device)
        shortlist = weight[indices]
        matrix = shortlist.double()
        if int(torch.linalg.matrix_rank(matrix)) != 2:
            continue
        inverse = torch.linalg.inv(matrix @ matrix.t())
        sample = rows[case['batch_index']].clone()
        hidden = sample[row].double()
        score = (matrix @ hidden).mean().half()
        ulp_up = float(torch.nextafter(score, torch.full_like(score, float('inf'))) - score)
        midpoint = float(score) + ulp_up / 2
        tested = outside = logit_mismatches = token_mismatches = 0
        first = None
        for j in range(args.samples):
            raw = hidden + torch.randn_like(hidden) * 0.0004
            offset = ((j % 16) - 7.5) * 0.0001
            target = matrix.new_tensor([midpoint + offset, midpoint - offset])
            # First constrain both FP64 scores, then store the perturbed
            # activation as FP16. Keep the other batch row unchanged.
            sample[row].copy_(raw + (matrix.T @ inverse @ (target - matrix @ raw)))
            full = torch.nn.functional.linear(sample, weight)[row]
            expected = int(full.argmax())
            if expected not in pair:
                outside += 1
                continue
            narrow = torch.nn.functional.linear(sample, shortlist)[row]
            actual = pair[int(narrow.argmax())]
            tested += 1
            logit_mismatches += not torch.equal(narrow, full[indices])
            token_mismatches += actual != expected
            if actual != expected and first is None:
                first = dict(iteration=j, ids=pair, full=full[indices].tolist(), narrow=narrow.tolist(),
                             full_id=expected, narrow_id=actual)
        results.append(dict(batch_index=case['batch_index'], row=row, tested=tested, outside_shortlist=outside,
                            logit_mismatches=logit_mismatches, token_mismatches=token_mismatches, first=first))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(results, stream, indent=2)


if __name__ == '__main__':
    main()
