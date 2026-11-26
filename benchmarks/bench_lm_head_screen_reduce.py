"""Compare full-vector and block-wise reduction in INT8 LM-head screening."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton

from bench_lm_head_screen import (
    collect_decode_inputs, latency_summary, load_qwen_weight, prepare_weights,
    screen, screen_block_reduce, timed_token,
)
from bench_lm_head_traffic import GRAPH_CALLS, elapsed_us, graph_for


def verify(reference, old_screen, reduced_screen):
    expected = reference()
    old_id, old_cert = old_screen()
    new_id, new_cert = reduced_screen()
    if bool(old_cert) != bool(new_cert):
        raise RuntimeError('The block reduction changed the certification decision')
    if bool(new_cert) and (int(new_id) != int(old_id) or int(new_id) != int(expected)):
        raise RuntimeError('Certified ID differs from the original screen or cuBLAS')
    return bool(new_cert)


def compare(inputs, weight, prepared, block_rows, rounds):
    x = inputs[0].clone()
    weight_t = weight.t()

    def reference():
        return (x @ weight_t).argmax()

    def full_vector():
        return screen(x, weight, prepared, block_rows)

    def block_reduce():
        return screen_block_reduce(x, weight, prepared, block_rows)

    def resolve(screening):
        winner, certified = screening()
        return winner if bool(certified) else reference()

    screening = {'full_vector': full_vector, 'block_reduce': block_reduce}
    certifications = []
    for row in inputs:
        x.copy_(row)
        certifications.append(verify(reference, full_vector, block_reduce))
    x.zero_()
    if verify(reference, full_vector, block_reduce) or int(reference()) != 0:
        raise RuntimeError('Zero input did not exercise first-ID tie fallback')

    # Captured timing excludes the CPU branch only. Each path still computes
    # its certification and the baseline still computes its top-1 ID.
    x.copy_(inputs[0])
    operations = {'cublas': reference, **screening}
    graphs = {name: graph_for(operation) for name, operation in operations.items()}
    gpu_us = {name: [] for name in operations}
    names = tuple(operations)
    for index in range(9):
        start = index % len(names)
        for name in names[start:] + names[:start]:
            gpu_us[name].append(elapsed_us(graphs[name].replay, 12) / GRAPH_CALLS)
    del graphs

    paths = {'cublas': reference, 'full_vector': lambda: resolve(full_vector),
             'block_reduce': lambda: resolve(block_reduce)}
    results = []
    for round_index in range(rounds):
        measurements = {name: [] for name in paths}
        for index, row in enumerate(inputs):
            x.copy_(row)
            torch.cuda.synchronize()
            start = (index + round_index) % len(names)
            observed = {}
            for name in names[start:] + names[:start]:
                token, duration = timed_token(paths[name])
                observed[name] = int(token)
                measurements[name].append(duration)
            if len(set(observed.values())) != 1:
                raise RuntimeError(f'Greedy token mismatch for input {index}: {observed}')
        results.append({
            'samples_us': measurements,
            'summary_us': {name: latency_summary(values) for name, values in measurements.items()},
        })
        print('round', round_index, 'rows', block_rows, results[-1]['summary_us'], flush=True)
    return dict(block_rows=block_rows, certified=certifications, gpu_samples_us=gpu_us,
                gpu_medians_us={name: median(values) for name, values in gpu_us.items()},
                rounds=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--block-rows', nargs='+', type=int, choices=(8, 16, 32), default=(16, 32))
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.rounds < 1:
        parser.error('--steps and --rounds must be positive')
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    inputs, transformers_version = collect_decode_inputs(args.snapshot, args.steps)
    weight = load_qwen_weight(args.snapshot / 'model.safetensors')
    prepared = prepare_weights(weight)
    results = [compare(inputs, weight, prepared, rows, args.rounds) for rows in args.block_rows]
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  transformers=transformers_version, inputs=len(inputs), results=results, status='PASS')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
