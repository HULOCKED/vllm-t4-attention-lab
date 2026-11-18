"""Measure single-row LM-head GEMV against a same-size streaming read."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from bench_lm_head_triton import K, N


VOCAB_SIZES = (512, 2048, 8192, 32768, 65536, 98304, N)
GRAPH_CALLS = 8
REPLAYS = 12
ROUNDS = 5


@triton.jit
def _read_reduce(weight, checksums, n_elements: tl.constexpr, block: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * block + tl.arange(0, block)
    values = tl.load(weight + offsets, offsets < n_elements, 0, cache_modifier='.cg')
    tl.store(checksums + pid, tl.sum(values.to(tl.float32), 0))


def graph_for(operation):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(GRAPH_CALLS):
            operation()
    return graph


def elapsed_us(operation, repeats):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        operation()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / repeats


def make_ops(x, weight):
    n_rows = weight.shape[0]
    n_elements = weight.numel()
    block = 4096
    grid = (triton.cdiv(n_elements, block),)
    output = torch.empty((1, n_rows), device=x.device, dtype=x.dtype)
    checksums = torch.empty(grid[0], device=x.device, dtype=torch.float32)
    weight_t = weight.t()

    def gemv():
        torch.mm(x, weight_t, out=output)

    def read():
        _read_reduce[grid](weight, checksums, n_elements, block, num_warps=4)

    return gemv, read, output, checksums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--profile', choices=('gemv', 'read'))
    parser.add_argument('--profile-vocab', type=int, choices=VOCAB_SIZES, default=N)
    args = parser.parse_args()
    if bool(args.output) == bool(args.profile):
        parser.error('choose either --output or --profile')
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    x = torch.randn((1, K), device='cuda', dtype=torch.float16)
    weight = torch.randn((N, K), device='cuda', dtype=torch.float16)
    if args.profile:
        gemv, read, _, _ = make_ops(x, weight[:args.profile_vocab])
        operation = gemv if args.profile == 'gemv' else read
        for _ in range(10):
            operation()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        operation()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return

    results = []
    for vocab in VOCAB_SIZES:
        weight_slice = weight[:vocab]
        gemv, read, output, checksums = make_ops(x, weight_slice)
        for _ in range(10):
            gemv()
            read()
        torch.cuda.synchronize()
        original = output.clone()
        eager_token = int(original.argmax())
        torch.testing.assert_close(checksums.sum(), weight_slice.sum(dtype=torch.float32), atol=0.15, rtol=1e-4)
        gemv_graph = graph_for(gemv)
        read_graph = graph_for(read)
        gemv_graph.replay()
        torch.testing.assert_close(output, original, atol=0, rtol=0)
        assert int(output.argmax()) == eager_token
        read_graph.replay()
        timings = {'gemv_graph_us': [], 'gemv_eager_us': [], 'read_graph_us': []}
        operations = (
            ('gemv_graph_us', gemv_graph.replay, GRAPH_CALLS),
            ('gemv_eager_us', gemv, 1),
            ('read_graph_us', read_graph.replay, GRAPH_CALLS),
        )
        for round_index in range(ROUNDS):
            for name, operation, graph_calls in (operations if round_index % 2 == 0 else operations[::-1]):
                timings[name].append(elapsed_us(operation, REPLAYS * GRAPH_CALLS // graph_calls) / graph_calls)
        result = dict(vocab=vocab, weight_bytes=weight_slice.numel() * weight_slice.element_size(),
                      medians={name: median(samples) for name, samples in timings.items()}, samples=timings)
        results.append(result)
        print(vocab, result['medians'], flush=True)
    args.output.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                                           triton=triton.__version__, results=results), indent=2) + '\n')


if __name__ == '__main__':
    main()
