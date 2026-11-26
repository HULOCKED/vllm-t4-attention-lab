"""Test one GPU-conditional cuBLAS fallback in a captured greedy LM head."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import triton

from bench_lm_head_screen import (
    collect_decode_inputs, latency_summary, load_qwen_weight, prepare_weights,
    screen_block_reduce, timed_token,
)


def conditional_greedy(x, weight_t, prepared, block_rows, fallback_marker=None):
    winner, certified = screen_block_reduce(x, weight_t.t(), prepared, block_rows)
    needs_fallback = torch.logical_not(certified)
    graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
    graph.begin_capture_to_if_node(needs_fallback)
    try:
        winner.copy_((x @ weight_t).argmax())
        if fallback_marker is not None:
            fallback_marker.fill_(True)
    finally:
        graph.end_capture_to_conditional_node()
    return winner


def capture(operation):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = operation()
    return graph, output


def probe():
    if not hasattr(torch.cuda.CUDAGraph, 'begin_capture_to_if_node'):
        raise RuntimeError('This PyTorch build does not expose CUDA Graph IF capture')
    flag = torch.zeros((), device='cuda', dtype=torch.bool)
    target = torch.empty((), device='cuda', dtype=torch.int64)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        target.fill_(1)
        graph.begin_capture_to_if_node(flag)
        try:
            target.fill_(17)
        finally:
            graph.end_capture_to_conditional_node()
    for enabled in (False, True, False, True):
        flag.fill_(enabled)
        graph.replay()
        if target.item() != (17 if enabled else 1):
            raise RuntimeError(f'Incorrect replay for condition {enabled}')
    print('GRAPH_IF_PROBE PASS', flush=True)


def summarize(samples, certified):
    return {
        name: {
            'all': latency_summary(values),
            'certified': latency_summary([v for v, c in zip(values, certified) if c]),
            'fallback': latency_summary([v for v, c in zip(values, certified) if not c]),
        }
        for name, values in samples.items()
    }


@torch.inference_mode()
def run(args):
    x_rows, transformers = collect_decode_inputs(args.snapshot, args.steps)
    weight = load_qwen_weight(args.snapshot / 'model.safetensors')
    weight_t = weight.t()
    prepared = prepare_weights(weight)
    x = x_rows[0].clone()
    branch_ran = torch.empty((), device=x.device, dtype=torch.bool)

    def reference():
        return (x @ weight_t).argmax()

    def screen():
        return screen_block_reduce(x, weight, prepared, args.block_rows)

    def gpu_branch():
        return conditional_greedy(x, weight_t, prepared, args.block_rows)

    def checked_branch():
        branch_ran.zero_()
        return conditional_greedy(x, weight_t, prepared, args.block_rows, branch_ran)

    def host_branch():
        winner, certified = screen()
        return winner if bool(certified) else reference()

    reference()
    screen()
    torch.cuda.synchronize()
    ref_graph, ref_token = capture(reference)
    gpu_graph, gpu_token = capture(gpu_branch)
    witness_graph, witness_token = capture(checked_branch)
    print('GRAPH_IF_CAPTURE PASS', flush=True)

    certified = []
    expected_ids = []
    # Interleave a guaranteed fallback twice with fast-path inputs to catch a
    # condition or output buffer accidentally retaining a previous replay.
    zero = torch.zeros_like(x)
    rows = [x_rows[0], zero, *x_rows, zero, x_rows[0]]
    for index, row in enumerate(rows):
        x.copy_(row)
        _, flag = screen()
        expected = reference().item()
        ref_graph.replay()
        gpu_graph.replay()
        witness_graph.replay()
        ids = (ref_token.item(), gpu_token.item(), witness_token.item())
        is_certified = bool(flag)
        if ids != (expected,) * 3 or branch_ran.item() == is_certified:
            raise RuntimeError(f'Replay mismatch at row {index}: {expected}, {ids}, certified={is_certified}')
        if index in (1, len(rows) - 2) and (is_certified or expected != 0):
            raise RuntimeError('Zero row did not exercise cuBLAS first-index tie fallback')
        if 2 <= index < len(rows) - 2:
            certified.append(is_certified)
            expected_ids.append(expected)
    print(f'GRAPH_IF_CORRECTNESS PASS inputs={len(certified)} certified={sum(certified)}', flush=True)

    # Use an actual fallback input as well as the zero tie when the sample
    # provides one. The reported input count always excludes synthetic rows.
    duration_rows = list(x_rows)
    timed_flags = list(certified)
    if all(certified):
        duration_rows.append(zero)
        timed_flags.append(False)
        expected_ids.append(0)
    if not any(certified):
        raise RuntimeError('No fast-path input to benchmark')

    paths = {'cublas_graph': (ref_graph, ref_token),
             'if_graph': (gpu_graph, gpu_token)}
    names = (*paths, 'host_branch')
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    rounds = []
    for trial in range(args.rounds):
        wall = {name: [] for name in names}
        gpu = {name: [] for name in paths}
        for index, row in enumerate(duration_rows):
            x.copy_(row)
            torch.cuda.synchronize()
            start = (index + trial) % len(names)
            for name in names[start:] + names[:start]:
                if name in paths:
                    graph, token = paths[name]
                    begin, end = events
                    started = perf_counter()
                    begin.record()
                    graph.replay()
                    end.record()
                    end.synchronize()
                    duration = (perf_counter() - started) * 1e6
                    gpu[name].append(begin.elapsed_time(end) * 1000)
                else:
                    token, duration = timed_token(host_branch)
                if token.item() != expected_ids[index]:
                    raise RuntimeError(f'{name} returned a different ID on trial {trial}, row {index}')
                wall[name].append(duration)
        rounds.append({'wall_us': wall, 'gpu_us': gpu,
                       'wall_summary_us': summarize(wall, timed_flags),
                       'gpu_summary_us': summarize(gpu, timed_flags)})
        print('GRAPH_IF_ROUND', trial, json.dumps({
            'gpu_all': {k: v['all'] for k, v in rounds[-1]['gpu_summary_us'].items()},
        }), flush=True)
    return {
        'status': 'PASS', 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'triton': triton.__version__, 'transformers': transformers,
        'block_rows': args.block_rows, 'real_inputs': len(certified),
        'certified': certified, 'timed_synthetic_fallback': all(certified), 'rounds': rounds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--block-rows', type=int, choices=(16, 32), default=16)
    parser.add_argument('--probe-only', action='store_true')
    args = parser.parse_args()
    if not args.probe_only and (args.snapshot is None or args.output is None):
        parser.error('--snapshot and --output are required for benchmark runs')
    if args.steps < 1 or args.rounds < 1:
        parser.error('--steps and --rounds must be positive')
    probe()
    if not args.probe_only:
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        report = run(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
