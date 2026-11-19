"""Attribute short Decode projection time in the audited T4 service trace."""

import argparse
from bisect import bisect_left
import gzip
import json
from pathlib import Path
import re
from statistics import median
from zipfile import ZipFile


STEP = re.compile(r'execute_context_0\(0\)_generation_1\((1|3)\)')
GATE_GRIDS = {1: [1216, 1, 1], 3: [8, 76, 1]}
LM_HEAD_GRIDS = {1: [9496, 1, 1], 3: [8, 1187, 1]}


def summarize(events):
    kernels = sorted((e for e in events if e.get('cat') == 'kernel'), key=lambda e: e['ts'])
    times = [e['ts'] for e in kernels]
    steps = sorted((e for e in events if e.get('cat') == 'gpu_user_annotation' and STEP.fullmatch(e['name'])),
                   key=lambda e: e['ts'])
    rows = {1: [], 3: []}
    for n, step in enumerate(steps):
        width = int(STEP.fullmatch(step['name'])[1])
        stop = step['ts'] + step['dur']
        forward = kernels[bisect_left(times, step['ts']):bisect_left(times, stop)]
        end = bisect_left(times, steps[n + 1]['ts']) if n + 1 < len(steps) else len(kernels)
        after = kernels[bisect_left(times, stop):end]
        gate = [e for e in forward if e['args'].get('grid') == GATE_GRIDS[width]]
        activation = [e for e in forward if 'mul_silu' in e['name']]
        projection = [e for e in after if e['args'].get('grid') == LM_HEAD_GRIDS[width]]
        if (len(gate) != 24 or len(activation) != 24 or len(projection) != 1
                or any(g['ts'] >= a['ts'] for g, a in zip(gate, activation, strict=True))):
            raise ValueError(f'Unexpected Qwen Decode kernel sequence for width {width}')
        rows[width].append(dict(step_us=step['dur'], gate_up_us=sum(e['dur'] for e in gate),
                                swiglu_us=sum(e['dur'] for e in activation), lm_head_us=projection[0]['dur'],
                                ngram_us=sum(e['dur'] for e in after if '_ngram_' in e['name'])))
    return {width: dict(steps=len(values), median_us={k: median(row[k] for row in values) for k in values[0]})
            for width, values in rows.items() if values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = {}
    with ZipFile(args.archive) as archive:
        for arm in ('A1', 'B', 'A2'):
            filenames = json.loads(archive.read(f'{arm}/trace-general-files.json'))
            rank0, = (n for n in filenames if n.startswith('trace/rank0.'))
            events = json.loads(gzip.decompress(archive.read(f'{arm}/{rank0}')))['traceEvents']
            report[arm] = summarize(events)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
