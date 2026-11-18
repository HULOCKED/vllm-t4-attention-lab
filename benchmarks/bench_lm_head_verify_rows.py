"""Measure candidate verification rows as separate GEMVs and as one projection."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from bench_lm_head_screen import load_qwen_weight
from bench_lm_head_traffic import GRAPH_CALLS, REPLAYS, ROUNDS, elapsed_us, graph_for
from bench_lm_head_triton import K, N


ROWS = (1, 2, 3, 4, 5)
INPUT_BATCHES = 16


def bench_rows(inputs, weight_t):
    batch_count, rows, _ = inputs.shape
    active = inputs[0].clone()
    serial_out = torch.empty((rows, N), device=inputs.device, dtype=inputs.dtype)
    batched_out = torch.empty_like(serial_out)
    serial_x = tuple(active.split(1))
    serial_y = tuple(serial_out.split(1))

    def serial():
        for x, out in zip(serial_x, serial_y):
            torch.mm(x, weight_t, out=out)

    def batched():
        torch.mm(active, weight_t, out=batched_out)

    max_abs = 0.0
    token_matches = 0
    for sample in inputs:
        active.copy_(sample)
        serial()
        batched()
        torch.testing.assert_close(batched_out, serial_out, atol=0.002, rtol=0.005)
        max_abs = max(max_abs, (batched_out - serial_out).abs().max().item())
        token_matches += int((batched_out.argmax(dim=1) == serial_out.argmax(dim=1)).sum())

    serial_graph = graph_for(serial)
    batched_graph = graph_for(batched)
    operations = (('serial', serial_graph.replay), ('batched', batched_graph.replay))
    samples = {name: [] for name, _ in operations}
    for round_index in range(ROUNDS):
        for name, op in (operations if round_index % 2 == 0 else operations[::-1]):
            samples[name].append(elapsed_us(op, REPLAYS) / GRAPH_CALLS)
    return dict(rows=rows, checks=rows * batch_count, token_matches=token_matches,
                max_abs_logit_error=max_abs, samples_us=samples,
                medians_us={key: median(times) for key, times in samples.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    weight_t = load_qwen_weight(args.model).t()
    inputs = torch.randn((INPUT_BATCHES, max(ROWS), K), device=weight_t.device, dtype=weight_t.dtype)
    results = []
    for rows in ROWS:
        result = bench_rows(inputs[:, :rows], weight_t)
        results.append(result)
        print(rows, result['medians_us'], result['token_matches'], result['checks'], flush=True)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton_input_shape=[N, K],
                  input_source='synthetic_distinct_rows', seed=42, results=results)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
