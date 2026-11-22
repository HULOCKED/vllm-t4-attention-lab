"""Verify and time a fused RoPE + paged KV write at Qwen Decode dimensions."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

import torch
import triton

from bench_lm_head_traffic import GRAPH_CALLS, REPLAYS, elapsed_us, graph_for

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernels.rope_kv_decode import run_rope_kv


def native_runner(triton_cache=False):
    import vllm._custom_ops  # Register operators from the installed wheel.

    rope = torch.ops._C.rotary_embedding.default
    cache = torch.ops._C_cache_ops.reshape_and_cache_flash.default
    if triton_cache:
        from vllm.v1.attention.ops.triton_reshape_and_cache_flash import triton_reshape_and_cache_flash
        cache = triton_reshape_and_cache_flash
    rope_count = len(rope._schema.arguments)
    if rope_count not in (6, 7, 8):
        raise RuntimeError(f'Unsupported native RoPE schema: {rope._schema}')
    if [a.name for a in rope._schema.arguments[6:]] not in (
        [], ['rope_dim_offset'], ['rope_dim_offset', 'inverse'],
    ):
        raise RuntimeError(f'Unsupported native RoPE arguments: {rope._schema}')
    scale = torch.ones((), device='cuda')
    suffix = (0, False)[:rope_count - 6]

    def run(x, pos, slots, cos, keys, values):
        q, k, v = x.split((896, 128, 128), dim=-1)
        rope(pos, q, k, 64, cos, True, *suffix)
        cache(k.view(-1, 2, 64), v.view(-1, 2, 64), keys, values, slots, 'auto', scale, scale)

    return run


def reference(x, positions, slots, table, keys, values):
    state = x[:, :1024].view(-1, 16, 64)
    a, b = state.float().chunk(2, dim=-1)
    c, s = table[positions].float().unsqueeze(1).chunk(2, dim=-1)
    state.copy_(torch.cat((a * c - b * s, b * c + a * s), dim=-1).half())
    valid = slots >= 0
    pages, offsets = slots[valid] // 16, slots[valid] % 16
    keys[pages, offsets] = state[valid, 14:]
    values[pages, offsets] = x[valid, 1024:].reshape(-1, 2, 64)


def make_cache(layout):
    if layout == 'interleaved':
        storage = torch.empty((8, 16, 2, 128), device='cuda', dtype=torch.float16)
        return storage.split(64, dim=-1)
    return tuple(torch.empty((8, 16, 2, 64), device='cuda', dtype=torch.float16) for _ in range(2))


def clone_state(state, layout):
    qkv, source_key, source_value = state
    keys, values = make_cache(layout)
    return qkv.clone(), keys.copy_(source_key), values.copy_(source_value)


def check_bits(expected, observed):
    return {name: int((a.view(torch.int16) != b.view(torch.int16)).sum())
            for name, a, b in zip(('qkv', 'key_cache', 'value_cache'), expected, observed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-vllm', action='store_true')
    parser.add_argument('--triton-cache', action='store_true',
                        help='Use the KV writer from the vLLM Triton Attention backend')
    parser.add_argument('--layout', choices=('dense', 'interleaved'), default='dense')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.triton_cache and not args.native_vllm:
        parser.error('--triton-cache requires --native-vllm')
    torch.manual_seed(20261121)
    angles = (torch.arange(2048, device='cuda')[:, None] *
              1_000_000 ** (-torch.arange(0, 64, 2, device='cuda') / 64))
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).half()
    native = native_runner(args.triton_cache) if args.native_vllm else None
    configs = (4, 8)
    shaped = (
        ([0], [0]), ([1], [15]), ([127], [16]), ([2047], [127]), ([127], [-1]),
        ([0, 16, 191], [16, 63, 2]), ([7, 31, 32, 127, 511, 1024, 2047, 0], [7, 11, -1, 28, 30, 60, 113, 127]),
    )
    cases = []
    for positions, slots in shaped:
        pos, slot = (torch.tensor(values, device='cuda', dtype=torch.int64) for values in (positions, slots))
        state = torch.randn((pos.numel(), 1152), device='cuda', dtype=torch.float16)
        original_key = torch.randn((8, 16, 2, 64), device='cuda', dtype=torch.float16)
        original_value = torch.randn_like(original_key)
        original = (state, original_key, original_value)
        want = clone_state(original, args.layout)
        (native or reference)(want[0], pos, slot, table, want[1], want[2])
        for warps in configs:
            got = clone_state(original, args.layout)
            run_rope_kv(got[0], pos, slot, table, got[0], got[1], got[2], num_warps=warps)
            cases.append(dict(positions=positions, slots=slots, warps=warps, mismatches=check_bits(want, got)))

    # Capture with fixed pointers and replay across positive, cross-page, and padding slots.
    replay_state, replay_k, replay_v = clone_state(
        (state[:1], original_key, original_value), args.layout)
    replay_pos, replay_slot = pos[:1].clone(), slot[:1].clone()
    def replay_op():
        run_rope_kv(replay_state, replay_pos, replay_slot, table, replay_state, replay_k, replay_v)

    replay_op()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay_op()
    replay_cases = []
    for position, live_slot in ((15, 15), (16, 16), (2047, 127), (64, -1)):
        replay_state.copy_(state[:1])
        replay_k.copy_(original_key)
        replay_v.copy_(original_value)
        replay_pos.fill_(position)
        replay_slot.fill_(live_slot)
        want = clone_state((state[:1], original_key, original_value), args.layout)
        (native or reference)(want[0], replay_pos, replay_slot, table, want[1], want[2])
        graph.replay()
        replay_cases.append(dict(position=position, slot=live_slot,
                                 mismatches=check_bits(want, (replay_state, replay_k, replay_v))))
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  native_vllm=args.native_vllm, triton_cache=args.triton_cache,
                  layout=args.layout, cache_stride=replay_k.stride(),
                  cases=cases, graph_replay_cases=replay_cases, status='FAIL')
    if any(any(case['mismatches'].values()) for case in cases + replay_cases):
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        raise RuntimeError('Fused path must preserve every QKV and cache element')

    # A single-token diagnostic typifies the observed 24 launches per Decode step.
    pos = torch.tensor([127], device='cuda', dtype=torch.int64)
    slot = torch.tensor([127], device='cuda', dtype=torch.int64)
    buffers = [(torch.randn((1, 1152), device='cuda', dtype=torch.float16), *make_cache(args.layout))
               for _ in range(24)]

    def split():
        for x, k, v in buffers:
            if native:
                native(x, pos, slot, table, k, v)
            else:
                run_rope_kv(x, pos, slot, table, x, k, v, write_cache=False)
                run_rope_kv(x, pos, slot, table, x, k, v, write_rope=False)

    def fused(warps):
        for x, k, v in buffers:
            run_rope_kv(x, pos, slot, table, x, k, v, num_warps=warps)

    ops = {'native' if native else 'split_triton': split,
           'fused_w4': lambda: fused(4), 'fused_w8': lambda: fused(8)}
    for op in ops.values():
        op()
    torch.cuda.synchronize()
    graphs = {name: graph_for(op) for name, op in ops.items()}
    for graph in graphs.values():
        graph.replay()
    order = list(graphs)
    samples = {name: [] for name in graphs}
    for round_index in range(9):
        shift = round_index % len(order)
        for name in order[shift:] + order[:shift]:
            samples[name].append(elapsed_us(graphs[name].replay, REPLAYS) / GRAPH_CALLS)
    report.update(status='PASS', timing_layers=len(buffers), round_means_us=samples,
                  p50_us={name: median(times) for name, times in samples.items()})
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
