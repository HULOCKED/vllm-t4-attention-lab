"""Benchmark a lossless 12-bit codebook for the Qwen FP16 LM head."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
import triton
import triton.language as tl

from bench_lm_head_traffic import GRAPH_CALLS, REPLAYS, ROUNDS, elapsed_us, graph_for
from bench_lm_head_triton import K, N


DIRECT_EXPONENTS = 12


@triton.jit
def _decode(index, table, mask, EXPONENTS: tl.constexpr):
    if EXPONENTS:
        # Exponent codes 0–11 map directly to FP16 exponents 1–12.
        escape = index >= EXPONENTS * 256
        bits = (((index & 3840) + 256) << 2) | ((index & 128) << 8) | ((index & 127) << 3)
        normal = bits.to(tl.uint16).to(tl.float16, bitcast=True)
        special = tl.load(table + index - EXPONENTS * 256, mask & escape, 0)
        return tl.where(escape, special, normal)
    return tl.load(table + index, mask, 0)


@triton.jit
def _unpack(lo, hi, table, pair_offsets, mask, DIRECT: tl.constexpr):
    low_bytes = tl.load(lo + pair_offsets, mask, 0).to(tl.uint32)
    high_nibbles = tl.load(hi + pair_offsets, mask, 0).to(tl.uint32)
    index_even = (low_bytes & 255) | ((high_nibbles & 15) << 8)
    index_odd = (low_bytes >> 8) | ((high_nibbles & 240) << 4)
    return _decode(index_even, table, mask, DIRECT), _decode(index_odd, table, mask, DIRECT)


@triton.jit
def _project(X, W, LO, HI, TABLE, Y, K: tl.constexpr, N: tl.constexpr,
             PAIRS: tl.constexpr, ROWS: tl.constexpr, PACKED: tl.constexpr, DIRECT: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    pair = tl.arange(0, PAIRS)
    offset = rows[:, None] * (K // 2) + pair[None, :]
    mask = (rows[:, None] < N) & (pair[None, :] < K // 2)
    if PACKED:
        even, odd = _unpack(LO, HI, TABLE, offset, mask, DIRECT)
    else:
        even = tl.load(W + 2 * offset, mask, 0)
        odd = tl.load(W + 2 * offset + 1, mask, 0)
    x_even = tl.load(X + 2 * pair, pair < K // 2, 0).to(tl.float32)
    x_odd = tl.load(X + 2 * pair + 1, pair < K // 2, 0).to(tl.float32)
    result = tl.sum(even.to(tl.float32) * x_even + odd.to(tl.float32) * x_odd, 1)
    tl.store(Y + rows, result, rows < N)


@triton.jit
def _verify_packed(W, LO, HI, TABLE, mismatches, PAIR_COUNT: tl.constexpr, BLOCK: tl.constexpr, DIRECT: tl.constexpr):
    indices = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = indices < PAIR_COUNT
    even, odd = _unpack(LO, HI, TABLE, indices, mask, DIRECT)
    expected_even = tl.load(W + 2 * indices, mask, 0)
    expected_odd = tl.load(W + 2 * indices + 1, mask, 0)
    different = (even.to(tl.uint16, bitcast=True) != expected_even.to(tl.uint16, bitcast=True)) | (
        odd.to(tl.uint16, bitcast=True) != expected_odd.to(tl.uint16, bitcast=True))
    tl.store(mismatches + tl.program_id(0), tl.sum(different.to(tl.int32), 0))


def load_codebook(path, direct):
    with path.open('rb') as checkpoint:
        header_size = int.from_bytes(checkpoint.read(8), 'little')
        tensor = json.loads(checkpoint.read(header_size))['model.embed_tokens.weight']
    if tensor['shape'] != [N, K] or tensor['dtype'] != 'BF16':
        raise ValueError('Unexpected tied embedding shape or dtype')
    byte_offset = 8 + header_size + tensor['data_offsets'][0]
    raw = np.memmap(path, mode='r', dtype='<u2', offset=byte_offset, shape=(N, K))
    unique_bf16 = np.zeros(65536, dtype=bool)
    for begin in range(0, N, 8192):
        unique_bf16[raw[begin:begin + 8192]] = True
    bf16_patterns = np.flatnonzero(unique_bf16).astype(np.uint32)
    fp16 = (bf16_patterns << 16).view(np.float32).astype(np.float16)
    fp16_patterns, codes = np.unique(fp16.view(np.uint16), return_inverse=True)
    if len(fp16_patterns) > 4096:
        raise ValueError('FP16 codebook exceeds the 12-bit index range')
    table_patterns = fp16_patterns
    if direct:
        exponents = (fp16_patterns >> 10) & 31
        normal = (exponents >= 1) & (exponents <= DIRECT_EXPONENTS) & ((fp16_patterns & 7) == 0)
        special = fp16_patterns[~normal]
        escape_base = DIRECT_EXPONENTS * 256
        if len(special) > 4096 - escape_base:
            raise ValueError('Outlier FP16 patterns exceed the escape code range')
        normal_patterns = fp16_patterns[normal]
        indices = np.empty_like(fp16_patterns)
        indices[normal] = (((exponents[normal] - 1) << 8) |
                           ((normal_patterns >> 8) & 128) | ((normal_patterns >> 3) & 127))
        indices[~normal] = np.arange(len(special), dtype=np.uint16) + escape_base
        codes = indices[codes]
        table_patterns = special
    encode_bf16 = np.zeros(65536, dtype=np.uint16)
    encode_bf16[bf16_patterns] = codes
    table = torch.from_numpy(table_patterns.view(np.float16)).cuda()
    weight = torch.empty((N, K), dtype=torch.float16, device='cuda')
    low = torch.empty((N, K // 2), dtype=torch.uint16, device='cuda')
    high = torch.empty_like(low, dtype=torch.uint8)
    for begin in range(0, N, 8192):
        rows = slice(begin, begin + 8192)
        original = raw[rows]
        encoded = encode_bf16[original]
        even, odd = encoded[:, ::2], encoded[:, 1::2]
        weight[rows].copy_(torch.from_numpy(original.copy()).view(torch.bfloat16).cuda().half())
        low[rows].copy_(torch.from_numpy((even & 255) | ((odd & 255) << 8)))
        high[rows].copy_(torch.from_numpy(((even >> 8) | ((odd >> 8) << 4)).astype(np.uint8)))
    pairs = N * K // 2
    block = 1024
    grid = (triton.cdiv(pairs, block),)
    mismatches = torch.empty(grid[0], dtype=torch.int32, device='cuda')
    _verify_packed[grid](weight, low, high, table, mismatches, pairs, block, DIRECT_EXPONENTS if direct else 0)
    if int(mismatches.sum()):
        raise RuntimeError('Packed weights failed the exhaustive GPU bit comparison')
    return weight, low, high, table, len(fp16_patterns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--direct', action='store_true', help='Decode common values arithmetically and look up outliers')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    weight, low, high, table, pattern_count = load_codebook(args.model, args.direct)
    direct_exponents = DIRECT_EXPONENTS if args.direct else 0
    print(f'{weight.numel()} FP16 weights verified bit for bit; {table.numel()} codebook entries', flush=True)
    inputs = torch.randn((16, 1, K), dtype=torch.float16, device='cuda')
    x = inputs[0].clone()
    reference = torch.empty((1, N), dtype=x.dtype, device=x.device)
    plain = torch.empty_like(reference)
    packed = torch.empty_like(reference)
    weight_t = weight.t()

    def cublas():
        torch.mm(x, weight_t, out=reference)

    results = []
    for rows, warps in ((4, 4), (8, 4), (16, 4), (32, 4), (16, 8)):
        grid = (triton.cdiv(N, rows),)

        def plain_kernel():
            _project[grid](x, weight, low, high, table, plain, K, N, triton.next_power_of_2(K // 2), rows,
                           False, 0, num_warps=warps)

        def packed_kernel():
            _project[grid](x, weight, low, high, table, packed, K, N, triton.next_power_of_2(K // 2), rows,
                           True, direct_exponents, num_warps=warps)

        for sample in inputs:
            x.copy_(sample)
            cublas()
            plain_kernel()
            packed_kernel()
            torch.testing.assert_close(packed, plain, atol=0, rtol=0)
            torch.testing.assert_close(packed, reference, atol=0.002, rtol=0.005)
            if int(reference.argmax()) != int(packed.argmax()):
                raise RuntimeError('The reference and packed projections disagree on greedy token ID')
        methods = {'cublas': cublas, 'triton_plain': plain_kernel, 'triton_packed': packed_kernel}
        graphs = {name: graph_for(op) for name, op in methods.items()}
        samples = {name: [] for name in methods}
        for r in range(ROUNDS):
            order = list(graphs) if r % 2 == 0 else list(reversed(graphs))
            for name in order:
                samples[name].append(elapsed_us(graphs[name].replay, REPLAYS) / GRAPH_CALLS)
        result = dict(rows=rows, warps=warps, medians_us={k: median(v) for k, v in samples.items()}, samples_us=samples)
        results.append(result)
        print(result['rows'], result['warps'], result['medians_us'], flush=True)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  verified_weight_values=weight.numel(), distinct_fp16_patterns=pattern_count,
                  direct=args.direct, codebook_entries=table.numel(), inputs=len(inputs),
                  baseline_bytes=weight.numel() * weight.element_size(),
                  packed_bytes=sum(t.numel() * t.element_size() for t in (low, high, table)), results=results)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
