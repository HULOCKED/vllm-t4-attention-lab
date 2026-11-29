"""Compare a shared INT8 weight scan with the original FP16 Decode GEMM."""

import argparse
import json
from math import ceil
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
                  BN: tl.constexpr, REFINE_K: tl.constexpr, UPPER_ID=None, RIVAL_ID=None,
                  ABSOLUTE_MARGIN: tl.constexpr = False, RANK_BITS: tl.constexpr = 0):
    row = tl.program_id(1)
    _refine_bounds(X + row * K, W, NORM + row, RADIUS, THRESHOLD + row,
                   LOW + row * TILES, HIGH + row * N, N, K, BN, REFINE_K, True,
                   IDS + row * TILES, UPPER + row * TILES, RIVAL + row * TILES,
                   None if UPPER_ID is None else UPPER_ID + row * TILES,
                   None if RIVAL_ID is None else RIVAL_ID + row * TILES, ABSOLUTE_MARGIN, RANK_BITS)


@triton.jit
def _batch_certify(NORM, LOW, IDS, UPPER, RIVAL, WINNER, CERTIFIED,
                   N: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr,
                   UPPER_ID=None, RIVAL_ID=None, RANK_BITS: tl.constexpr = 0):
    row = tl.program_id(0)
    offset = row * TILES
    _certify_blocks(NORM + row, LOW + offset, IDS + offset, UPPER + offset,
                    RIVAL + offset, WINNER + row, CERTIFIED + row, N, TILES, BLOCK,
                    None if UPPER_ID is None else UPPER_ID + offset,
                    None if RIVAL_ID is None else RIVAL_ID + offset, RANK_BITS)


def batch_screen(x, weight, prepared, vocab_tile, score_mode, compilation=None, *, certification='strict',
                 packed_order=False):
    q, scale, radius, exact_radius = prepared
    n, k = q.shape
    batch = x.size(0)
    tiles = triton.cdiv(n, vocab_tile)
    high = x.new_empty((batch, n))
    rank_bits = vocab_tile.bit_length() - 1 if packed_order else 0
    if packed_order:
        low = x.new_empty((batch, tiles))
        upper, rival = x.new_empty((2, batch, tiles), dtype=torch.int32).unbind()
    else:
        low, upper, rival = x.new_empty((3, batch, tiles)).unbind()
    ids = x.new_empty((batch, tiles), dtype=torch.int32)
    upper_ids, rival_ids = (x.new_empty((2, batch, tiles), dtype=torch.int32).unbind()
                             if certification != 'strict' and not packed_order else (None, None))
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
                                  triton.next_power_of_2(k), upper_ids, rival_ids, certification == 'absolute', rank_bits,
                                  num_warps=4)
    _batch_certify[(batch,)](norm, low, ids, upper, rival, winner, certified, n, tiles,
                              triton.next_power_of_2(tiles), upper_ids, rival_ids, rank_bits, num_warps=8)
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


def probe_narrow_gemm(batch, weight, row_id, winner, rival):
    """Look for decision drift near a real margin when changing vocab width."""
    indices = torch.tensor(sorted((winner, rival)), device=weight.device)
    shortlist = weight.index_select(0, indices)
    direction = shortlist[0].double() - shortlist[1].double()
    direction_norm = float(direction.square().sum())
    if direction_norm == 0:
        return dict(tested=0, skipped_identical_weight=True)
    hidden = batch[row_id].double()
    current_margin = float(hidden @ direction)
    perturbed = batch.clone()
    matches = mismatched_logits = outside_shortlist = 0
    first_mismatch = None
    # Make the original top pair cross near zero FP64 margin. Keep other
    # activation rows and the full reference GEMM batch shape unchanged.
    for step in range(-16, 17):
        target_margin = step * 0.0005
        perturbed[row_id].copy_(hidden + ((target_margin - current_margin) / direction_norm) * direction)
        full = torch.nn.functional.linear(perturbed, weight)[row_id]
        exact_winner = int(full.argmax())
        if exact_winner not in (winner, rival):
            outside_shortlist += 1
            continue
        small = torch.nn.functional.linear(perturbed, shortlist)[row_id]
        original_pair = full[indices]
        mismatched_logits += not torch.equal(original_pair, small)
        small_winner = int(indices[small.argmax()])
        matches += (small_winner == exact_winner)
        if small_winner != exact_winner and first_mismatch is None:
            first_mismatch = dict(target_margin=target_margin, indices=indices.tolist(),
                                  full_pair=original_pair.tolist(), narrow_pair=small.tolist(),
                                  reference=exact_winner, narrow=small_winner)
    return dict(tested=33 - outside_shortlist, outside_shortlist=outside_shortlist, matches=matches,
                mismatched_logits=mismatched_logits, first_mismatch=first_mismatch)


def audit_uncertified(rows, weight, exact_radii, flags, certification, probe_narrow=False):
    findings = []
    for batch_idx, (row, certified) in enumerate(zip(rows, flags, strict=True)):
        if all(certified):
            continue
        logits = torch.nn.functional.linear(row, weight)
        for row_idx, ok in enumerate(certified):
            if ok:
                continue
            hidden = row[row_idx].double()
            exact_chunks, absolute_chunks = [], []
            for block in weight.split(4096):
                block_fp64 = block.double()
                exact_chunks.append(block_fp64 @ hidden)
                if certification == 'absolute':
                    absolute_chunks.append(block_fp64.abs() @ hidden.abs())
            exact = torch.cat(exact_chunks)
            norm = 1.0001 * hidden.norm()
            margin = (0.0002001 * torch.cat(absolute_chunks) + 1e-12 * norm
                      if certification == 'absolute' else exact_radii.double() * norm)
            lower, upper = (exact - margin).half(), (exact + margin).half()
            winner = int(logits[row_idx].argmax())
            indices = torch.arange(logits.size(1), device=weight.device)
            earlier = (upper >= lower[winner]) & (indices < winner)
            later = (upper > lower[winner]) & (indices > winner)
            competitor_ids = (earlier | later).nonzero()[:, 0]
            order = upper[competitor_ids].argsort(descending=True, stable=True)
            rivals = competitor_ids[order[:4]].tolist()
            scores = logits[row_idx].topk(2).values.tolist()
            findings.append(dict(batch_index=batch_idx, row=row_idx, native_winner=winner,
                                 native_top_two=scores, native_tie=scores[0] == scores[1],
                                 native_outside_rounded_bounds=int(((logits[row_idx] < lower)
                                                                     | (logits[row_idx] > upper)).sum()),
                                 winner_bounds=[float(lower[winner]), float(upper[winner])],
                                 possible_competitors=len(competitor_ids),
                                 competitors=[dict(id=i, native_logit=float(logits[row_idx, i]),
                                                   bounds=[float(lower[i]), float(upper[i])]) for i in rivals]))
            if probe_narrow and len(competitor_ids) == 1:
                findings[-1]['narrow_gemm_probe'] = probe_narrow_gemm(row, weight, row_idx, winner, rivals[0])
    return findings


def compare(rows, weight, prepared, batch, vocab_tile, rounds, use_graph_if, score_mode, profile_dir,
            certification='strict', audit=False, packed_order=False, probe_narrow=False):
    rows = rows.reshape(-1, batch, rows.size(-1))
    x = rows[0].clone()
    branch_ran = x.new_empty((), dtype=torch.bool)

    def reference():
        return torch.nn.functional.linear(x, weight).argmax(dim=1)

    def screen():
        return batch_screen(x, weight, prepared, vocab_tile, score_mode, certification=certification,
                            packed_order=packed_order)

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
    batch_screen(x, weight, prepared, vocab_tile, score_mode, compilation, certification=certification,
                 packed_order=packed_order)
    torch.cuda.synchronize()
    paths = {'fp16_gemm': capture(reference), 'shared_screen': capture(screen)}
    if use_graph_if:
        paths['guarded'] = capture(guarded)
        witness_graph, witness_ids = capture(witness)

    zero = torch.zeros_like(x)
    mixed = rows[0].clone()
    mixed[-1].zero_()
    repeated = rows[-1, :1].expand_as(x)
    tie_aware = certification != 'strict'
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
        if index == len(rows) and (flag != [tie_aware] * batch or expected != [0] * batch):
            raise RuntimeError('All-zero batch must preserve first-index tie behavior')
        if index == len(rows) + 1 and (flag[-1] != tie_aware or expected[-1] != 0):
            raise RuntimeError('Mixed batch must preserve its zero-row tie behavior')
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
        stats = {name: dict(latency_summary(values), p99_us=sorted(values)[ceil(0.99 * len(values)) - 1])
                 for name, values in times.items()}
        results.append(dict(samples_us=times, stats_us=stats))
        print('LM_HEAD_BATCH_ROUND', batch, vocab_tile, trial, json.dumps(stats), flush=True)
    output = dict(batch=batch, vocab_tile=vocab_tile, flags=flags, rounds=results, compiled_score=compilation)
    if audit:
        output['uncertified'] = audit_uncertified(rows, weight, prepared[-1], flags, certification, probe_narrow)
        print('LM_HEAD_BATCH_UNCERTIFIED', batch, json.dumps(output['uncertified']), flush=True)
    if profile_dir is not None:
        x.copy_(rows[0])
        layout = '_packed' if packed_order else ''
        trace = profile_dir / f'{score_mode}{layout}_b{batch}_tile{vocab_tile}.json'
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
    parser.add_argument('--certification', choices=('strict', 'tie', 'absolute'), default='strict')
    parser.add_argument('--audit-uncertified', action='store_true')
    parser.add_argument('--packed-order', action='store_true')
    parser.add_argument('--probe-narrow', action='store_true')
    args = parser.parse_args()
    if args.steps < 1 or args.rounds < 1:
        parser.error('steps and rounds must be positive')
    if args.packed_order and args.certification == 'strict':
        parser.error('--packed-order requires tie-aware certification')
    if args.probe_narrow and not args.audit_uncertified:
        parser.error('--probe-narrow requires --audit-uncertified')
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
                       args.score_mode, args.profile_dir, certification=args.certification,
                       audit=args.audit_uncertified, packed_order=args.packed_order, probe_narrow=args.probe_narrow)
               for batch in (2, 4) for tile in args.vocab_tiles]
    report = dict(status='PASS', gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  triton=triton.__version__, transformers=transformers, graph_if=have_graph_if,
                  real_rows=len(rows), score_mode=args.score_mode, certification=args.certification,
                  packed_order=args.packed_order, elapsed_s=perf_counter() - started, results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)


if __name__ == '__main__':
    main()
