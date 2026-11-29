"""Compare a shared INT8 weight scan with the original FP16 Decode GEMM."""

import argparse
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter

import torch
import triton
import triton.language as tl

from bench_lm_head_graph_fallback import capture, probe
from bench_lm_head_screen import (
    _certify_blocks, _refine_bounds, collect_decode_inputs, latency_summary,
    load_qwen_weight, prepare_weights,
)


@triton.jit
def _batch_score_bounds(X, Q, SCALE, RADIUS, NORM, LOW, HIGH, B: tl.constexpr,
                        N: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr,
                        BN: tl.constexpr, BK: tl.constexpr):
    block = tl.program_id(0)
    # Tensor Cores require a wider tile than these small Decode batches.
    batch = tl.arange(0, 16)
    vocab = block * BN + tl.arange(0, BN)
    depth = tl.arange(0, BK)
    acc = tl.full((16, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        hidden = start * BK + depth
        x = tl.load(X + batch[:, None] * K + hidden[None, :],
                    (batch[:, None] < B) & (hidden[None, :] < K), 0)
        q = tl.load(Q + vocab[:, None] * K + hidden[None, :],
                    (vocab[:, None] < N) & (hidden[None, :] < K), 0)
        # INT8 to FP16 is exact. The same FP32 accumulation slack used by
        # prepare_weights covers the rounded scaling and accumulation.
        acc = tl.dot(x, tl.trans(q.to(tl.float16)), acc)
    scale = tl.load(SCALE + vocab, vocab < N, 0)
    radius = tl.load(RADIUS + vocab, vocab < N, 0)
    norm = tl.load(NORM + batch, batch < B, 0)
    score = acc * scale[None, :]
    error = norm[:, None] * radius[None, :]
    lower = (score - error).to(tl.float16).to(tl.float32)
    tl.store(LOW + batch * TILES + block,
             tl.max(tl.where(vocab[None, :] < N, lower, float('-inf')), 1), batch < B)
    tl.store(HIGH + batch[:, None] * N + vocab[None, :], score + error,
             (batch[:, None] < B) & (vocab[None, :] < N))


@triton.jit
def _batch_score_simt(X, Q, SCALE, RADIUS, NORM, LOW, HIGH, B: tl.constexpr,
                      N: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr,
                      BN: tl.constexpr, BK: tl.constexpr):
    block = tl.program_id(0)
    vocab = block * BN + tl.arange(0, BN)
    hidden = tl.arange(0, BK)
    q = tl.load(Q + vocab[:, None] * K + hidden[None, :],
                (vocab[:, None] < N) & (hidden[None, :] < K), 0).to(tl.float32)
    scale = tl.load(SCALE + vocab, vocab < N, 0)
    radius = tl.load(RADIUS + vocab, vocab < N, 0)
    for row in tl.static_range(B):
        x = tl.load(X + row * K + hidden, hidden < K, 0).to(tl.float32)
        norm = tl.load(NORM + row)
        score = tl.sum(q * x[None, :], 1) * scale
        error = norm * radius
        lower = (score - error).to(tl.float16).to(tl.float32)
        tl.store(LOW + row * TILES + block, tl.max(tl.where(vocab < N, lower, float('-inf')), 0))
        tl.store(HIGH + row * N + vocab, score + error, vocab < N)


@triton.jit
def _batch_refine(X, W, NORM, RADIUS, THRESHOLD, LOW, HIGH, IDS, UPPER, RIVAL,
                  N: tl.constexpr, K: tl.constexpr, TILES: tl.constexpr,
                  BN: tl.constexpr, REFINE_K: tl.constexpr):
    row = tl.program_id(1)
    _refine_bounds(X + row * K, W, NORM + row, RADIUS, THRESHOLD + row,
                   LOW + row * TILES, HIGH + row * N, N, K, BN, REFINE_K, True,
                   IDS + row * TILES, UPPER + row * TILES, RIVAL + row * TILES)


@triton.jit
def _batch_certify(NORM, LOW, IDS, UPPER, RIVAL, WINNER, CERTIFIED,
                   N: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offset = row * TILES
    _certify_blocks(NORM + row, LOW + offset, IDS + offset, UPPER + offset,
                    RIVAL + offset, WINNER + row, CERTIFIED + row, N, TILES, BLOCK)


def batch_screen(x, weight, prepared, vocab_tile, score_mode, compilation=None):
    q, scale, radius, exact_radius = prepared
    n, k = q.shape
    batch = x.size(0)
    tiles = triton.cdiv(n, vocab_tile)
    high = x.new_empty((batch, n))
    low, upper, rival = x.new_empty((3, batch, tiles)).unbind()
    ids = x.new_empty((batch, tiles), dtype=torch.int32)
    winner = x.new_empty(batch, dtype=torch.int64)
    certified = x.new_empty(batch, dtype=torch.bool)
    norm = (1.0001 * x.double().norm(dim=1)).float()
    score = _batch_score_simt if score_mode == 'simt' else _batch_score_bounds
    score_k = triton.next_power_of_2(k) if score_mode == 'simt' else 64
    kernel = score[(tiles,)](x, q, scale, radius, norm, low, high,
                             batch, n, k, tiles, vocab_tile, score_k, num_warps=4)
    if compilation is not None:
        ptx = kernel.asm['ptx']
        compilation.update(dict(tensor_instructions=len(re.findall(r'\b(?:wmma\.mma|mma\.sync)', ptx)),
                                fp32_fma=len(re.findall(r'\bfma\.[\w.]*f32\b', ptx)),
                                registers=kernel.n_regs, spills=kernel.n_spills))
    threshold = low.amax(dim=1)
    _batch_refine[(tiles, batch)](x, weight, norm, exact_radius, threshold, low, high,
                                  ids, upper, rival, n, k, tiles, vocab_tile,
                                  triton.next_power_of_2(k), num_warps=4)
    _batch_certify[(batch,)](norm, low, ids, upper, rival, winner, certified, n, tiles,
                              triton.next_power_of_2(tiles), num_warps=8)
    return winner, certified


def profile_screen(graph, path):
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as profiler:
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
    profiler.export_chrome_trace(str(path))
    events = json.loads(path.read_text(encoding='utf-8'))['traceEvents']
    grouped = {}
    for event in events:
        if event.get('cat') == 'kernel':
            grouped.setdefault(event['name'], []).append(event['dur'])
    if not grouped:
        raise RuntimeError('CUDA kernel activities missing from profile')
    return {name: dict(count=len(times), median_us=median(times)) for name, times in grouped.items()}


def compare(rows, weight, prepared, batch, vocab_tile, rounds, use_graph_if, score_mode, profile_dir):
    rows = rows.reshape(-1, batch, rows.size(-1))
    x = rows[0].clone()
    branch_ran = x.new_empty((), dtype=torch.bool)

    def reference():
        return torch.nn.functional.linear(x, weight).argmax(dim=1)

    def screen():
        return batch_screen(x, weight, prepared, vocab_tile, score_mode)

    def guarded(marker=None):
        winner, certified = screen()
        # Recompute the original full GEMM for any uncertified row. A subset
        # can select a different cuBLAS algorithm and change the greedy IDs.
        graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
        graph.begin_capture_to_if_node(torch.logical_not(certified.all()))
        try:
            winner.copy_(reference())
            if marker is not None:
                marker.fill_(True)
        finally:
            graph.end_capture_to_conditional_node()
        return winner

    def witness():
        branch_ran.zero_()
        return guarded(branch_ran)

    reference()
    compilation = {}
    batch_screen(x, weight, prepared, vocab_tile, score_mode, compilation)
    torch.cuda.synchronize()
    paths = {'fp16_gemm': capture(reference), 'shared_screen': capture(screen)}
    if use_graph_if:
        paths['guarded'] = capture(guarded)
        witness_graph, witness_ids = capture(witness)

    zero = torch.zeros_like(x)
    mixed = rows[0].clone()
    mixed[-1].zero_()
    repeated = rows[-1, :1].expand_as(x)
    expected_ids, flags = [], []
    for index, row in enumerate([*rows, zero, mixed, repeated, rows[0]]):
        x.copy_(row)
        ref_graph, ref_ids = paths['fp16_gemm']
        screen_graph, (screen_ids, certified) = paths['shared_screen']
        ref_graph.replay()
        screen_graph.replay()
        flag = certified.tolist()
        expected = ref_ids.tolist()
        if any(ok and a != b for ok, a, b in zip(flag, expected, screen_ids.tolist(), strict=True)):
            raise RuntimeError(f'Incorrect certified ID at batch {batch}, sample {index}')
        if use_graph_if:
            witness_graph.replay()
            if witness_ids.tolist() != expected or bool(branch_ran) != (not all(flag)):
                raise RuntimeError(f'Incorrect conditional replay at batch {batch}, sample {index}')
        if index == len(rows) and (any(flag) or expected != [0] * batch):
            raise RuntimeError('All-zero batch must exercise the first-index tie fallback')
        if index == len(rows) + 1 and (flag[-1] or expected[-1] != 0):
            raise RuntimeError('A single uncertain row must require full batch fallback')
        if index < len(rows):
            expected_ids.append(expected)
            flags.append(flag)

    print('LM_HEAD_BATCH_CORRECTNESS', batch, vocab_tile, len(rows),
          'certified rows', sum(sum(f) for f in flags), 'certified batches', sum(map(all, flags)), flush=True)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    names = list(paths)
    results = []
    for trial in range(rounds):
        times = {name: [] for name in names}
        for index, row in enumerate(rows):
            x.copy_(row)
            offset = (index + trial) % len(names)
            for name in names[offset:] + names[:offset]:
                graph, output = paths[name]
                begin.record()
                graph.replay()
                end.record()
                end.synchronize()
                times[name].append(begin.elapsed_time(end) * 1000)
                if name != 'shared_screen' and output.tolist() != expected_ids[index]:
                    raise RuntimeError(f'{name} changed output during timing')
        stats = {name: latency_summary(values) for name, values in times.items()}
        results.append(dict(samples_us=times, stats_us=stats))
        print('LM_HEAD_BATCH_ROUND', batch, vocab_tile, trial, json.dumps(stats), flush=True)
    output = dict(batch=batch, vocab_tile=vocab_tile, flags=flags, rounds=results, compiled_score=compilation)
    if profile_dir is not None:
        x.copy_(rows[0])
        trace = profile_dir / f'{score_mode}_b{batch}_tile{vocab_tile}.json'
        output['profile'] = profile_screen(paths['shared_screen'][0], trace)
        print('LM_HEAD_BATCH_PROFILE', batch, vocab_tile, json.dumps(dict(compilation=compilation,
              kernel_us=output['profile'])), flush=True)
    return output


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--vocab-tiles', type=int, choices=(16, 32, 64), nargs='+', default=[16, 32])
    parser.add_argument('--score-mode', choices=('dot', 'simt'), default='dot')
    parser.add_argument('--profile-dir', type=Path)
    parser.add_argument('--require-graph-if', action='store_true')
    args = parser.parse_args()
    if args.steps < 1 or args.rounds < 1:
        parser.error('steps and rounds must be positive')
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    have_graph_if = hasattr(torch.cuda.CUDAGraph, 'begin_capture_to_if_node')
    if args.require_graph_if and not have_graph_if:
        raise RuntimeError('CUDA Graph IF support is required')
    if have_graph_if:
        probe()
    activations, transformers = collect_decode_inputs(args.snapshot, args.steps)
    # Group tokens from distinct prompts at the same Decode ordinal.
    rows = activations.reshape(-1, args.steps, activations.size(-1)).transpose(0, 1).contiguous()
    rows = rows.view(-1, rows.size(-1))
    weight = load_qwen_weight(args.snapshot / 'model.safetensors')
    prepared = prepare_weights(weight)
    if args.profile_dir is not None:
        args.profile_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    results = [compare(rows, weight, prepared, batch, tile, args.rounds, have_graph_if,
                       args.score_mode, args.profile_dir)
               for batch in (2, 4) for tile in args.vocab_tiles]
    report = dict(status='PASS', gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  triton=triton.__version__, transformers=transformers, graph_if=have_graph_if,
                  real_rows=len(rows), score_mode=args.score_mode,
                  elapsed_s=perf_counter() - started, results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)


if __name__ == '__main__':
    main()
