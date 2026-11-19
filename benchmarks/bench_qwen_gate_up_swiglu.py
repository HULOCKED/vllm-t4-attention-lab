"""Evaluate fusion of Qwen2's gate/up projection and SwiGLU for short Decode."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from bench_lm_head_traffic import GRAPH_CALLS, REPLAYS, ROUNDS, elapsed_us, graph_for


@triton.jit
def _silu_mul(g, u):
    # Preserve the FP16 boundaries of GEMM and native vLLM SiLU.
    g = g.to(tl.float16).to(tl.float32)
    u = u.to(tl.float16).to(tl.float32)
    activated = (g / (1 + tl.exp(-g))).to(tl.float16).to(tl.float32)
    return activated * u


@triton.jit
def _activation(GU, Y, I: tl.constexpr, BLOCK: tl.constexpr):
    m = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(GU + (2 * m) * I + i, i < I, 0)
    u = tl.load(GU + (2 * m + 1) * I + i, i < I, 0)
    tl.store(Y + m * I + i, _silu_mul(g, u), i < I)


@triton.jit
def _gemv_fused(X, W, Y, M: tl.constexpr, K: tl.constexpr, I: tl.constexpr,
                ROWS: tl.constexpr, BK: tl.constexpr):
    neurons = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BK)
    mask = (neurons[:, None] < I) & (cols[None, :] < K)
    offset = neurons[:, None] * K + cols[None, :]
    gate = tl.load(W + offset, mask, 0).to(tl.float32)
    up = tl.load(W + I * K + offset, mask, 0).to(tl.float32)
    for m in tl.static_range(M):
        x = tl.load(X + m * K + cols, cols < K, 0).to(tl.float32)
        g = tl.sum(gate * x[None, :], axis=1)
        u = tl.sum(up * x[None, :], axis=1)
        tl.store(Y + m * I + neurons, _silu_mul(g, u), neurons < I)


@triton.jit
def _dot_fused(X, W, Y, M: tl.constexpr, K: tl.constexpr, I: tl.constexpr,
               BN: tl.constexpr, BK: tl.constexpr, PACKED: tl.constexpr):
    ms = tl.arange(0, 16)
    ns = tl.program_id(0) * BN + tl.arange(0, BN)
    weight_rows = ns if PACKED else ns // 2 + (ns % 2) * I
    ks = tl.arange(0, BK)
    acc = tl.full((16, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        curr = start * BK + ks
        x = tl.load(X + ms[:, None] * K + curr[None, :],
                    (ms[:, None] < M) & (curr[None, :] < K), 0)
        w = tl.load(W + weight_rows[None, :] * K + curr[:, None],
                    (ns[None, :] < 2 * I) & (curr[:, None] < K), 0)
        acc = tl.dot(x, w, acc)
    g, u = tl.split(tl.reshape(acc, (16, BN // 2, 2)))
    i = tl.program_id(0) * (BN // 2) + tl.arange(0, BN // 2)
    tl.store(Y + ms[:, None] * I + i[None, :], _silu_mul(g, u), (ms[:, None] < M) & (i[None, :] < I))


def weights(snapshot, layer):
    with (snapshot / 'model.safetensors').open('rb') as stream:
        size = int.from_bytes(stream.read(8), 'little')
        header = json.loads(stream.read(size))
        parts = []
        for name in ('gate_proj', 'up_proj'):
            tensor = header[f'model.layers.{layer}.mlp.{name}.weight']
            if tensor['dtype'] != 'BF16':
                raise ValueError('Expected the Qwen BF16 checkpoint')
            begin, end = tensor['data_offsets']
            stream.seek(8 + size + begin)
            data = bytearray(stream.read(end - begin))
            parts.append(torch.frombuffer(data, dtype=torch.bfloat16).reshape(tensor['shape']).to('cuda', dtype=torch.float16))
    return torch.cat(parts, dim=0)


def make_operations(x, w, packed, gu, y, native=False):
    m, k = x.shape
    i = y.shape[1]
    w_t = w.t()

    def baseline():
        torch.mm(x, w_t, out=gu)
        _activation[(m, triton.cdiv(i, 512))](gu, y, i, 512)

    yield 'baseline', baseline
    if native:
        def native_vllm():
            torch.mm(x, w_t, out=gu)
            torch.ops._C.silu_and_mul(y, gu)

        yield 'native_vllm', native_vllm
    for rows, warps in ((2, 4), (4, 4), (8, 4), (16, 4), (16, 8)):
        def reduction(rows=rows, warps=warps):
            _gemv_fused[(triton.cdiv(i, rows),)](x, w, y, m, k, i, rows,
                                                triton.next_power_of_2(k), num_warps=warps)

        yield f'reduction_{rows}_w{warps}', reduction
    for bn, bk in ((32, 32), (64, 32), (128, 32), (64, 64), (128, 64)):
        def dot(bn=bn, bk=bk):
            _dot_fused[(triton.cdiv(2 * i, bn),)](x, packed, y, m, k, i, bn, bk, True, num_warps=4, num_stages=2)

        yield f'dot_{bn}x{bk}', dot

    def dot_native_layout():
        _dot_fused[(triton.cdiv(2 * i, 64),)](x, w, y, m, k, i, 64, 64, False, num_warps=4, num_stages=2)

    yield 'dot_native_layout_64x64', dot_native_layout


def benchmark(w, m, inputs=None, native=False, selected_only=False):
    i, k = w.shape[0] // 2, w.shape[1]
    packed = torch.stack((w[:i], w[i:]), dim=1).reshape_as(w)
    if inputs is None:
        inputs = torch.randn((8, m, k), dtype=w.dtype, device=w.device)
    x = inputs[0].contiguous().clone()
    gu = w.new_empty((m, 2 * i))
    y = w.new_empty((m, i))
    operations = dict(make_operations(x, w, packed, gu, y, native))
    if selected_only:
        selected = {'baseline', 'native_vllm', 'dot_64x64', 'dot_native_layout_64x64'}
        operations = {name: fn for name, fn in operations.items() if name in selected}
    reference = 'native_vllm' if native else 'baseline'
    error = dict.fromkeys(operations, 0.0)
    for sample in inputs:
        x.copy_(sample)
        operations[reference]()
        expected = y.clone()
        for name, run in operations.items():
            run()
            torch.testing.assert_close(y, expected, atol=0.002, rtol=0.006)
            error[name] = max(error[name], float((y - expected).abs().max()))
    graphs = {name: graph_for(run) for name, run in operations.items()}
    samples = {name: [] for name in graphs}
    for r in range(ROUNDS):
        for name in graphs if r % 2 == 0 else reversed(graphs):
            samples[name].append(elapsed_us(graphs[name].replay, REPLAYS) / GRAPH_CALLS)
    result = {name: dict(median_us=median(times), samples_us=times, max_abs_error=error[name])
              for name, times in samples.items()}
    return dict(rows=m, inputs=len(inputs), results=result)


@torch.inference_mode()
def capture_activations(snapshot, workload, layers):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa'
    ).eval().cuda()
    hidden_rows = {layer: [] for layer in layers}

    def hook(layer):
        def capture(_module, args):
            if args[0].shape[1] == 3:
                hidden_rows[layer].append(args[0][0].detach().clone())

        return capture

    handles = [model.model.layers[i].mlp.register_forward_pre_hook(hook(i)) for i in layers]
    try:
        rows = json.loads(workload.read_text(encoding='utf-8'))
        for row in rows:
            prefix = row['prompt'] + row['output_token_ids'][:5]
            continuation = row['output_token_ids'][5:8]
            cache = model.model(input_ids=torch.tensor([prefix], device='cuda'), use_cache=True).past_key_values
            model.model(input_ids=torch.tensor([continuation], device='cuda'), past_key_values=cache,
                        use_cache=True)
    finally:
        for handle in handles:
            handle.remove()
    if not rows or any(len(values) != len(rows) for values in hidden_rows.values()):
        raise RuntimeError('Unexpected number of captured MLP inputs')
    return {layer: torch.stack(values) for layer, values in hidden_rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--layers', type=int, nargs='+', default=(0, 12, 23))
    parser.add_argument('--activation-workload', type=Path, help='Archive of fixed prompt and output IDs')
    parser.add_argument('--native-vllm', action='store_true', help='Also compare the installed CUDA SwiGLU op')
    parser.add_argument('--selected-only', action='store_true', help='Keep the two 64x64 fusion candidates')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if args.native_vllm:
        import vllm._custom_ops

    captured = capture_activations(args.snapshot, args.activation_workload, args.layers) if args.activation_workload else {}
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__, layers=[],
                  input_source='teacher_forced_fp16' if captured else 'synthetic', native_vllm=args.native_vllm)
    for layer in args.layers:
        w = weights(args.snapshot, layer)
        for m in (1, 3):
            inputs = captured[layer][:, :m] if captured else None
            result = benchmark(w, m, inputs, args.native_vllm, args.selected_only)
            report['layers'].append(dict(layer=layer, weight_shape=list(w.shape), **result))
            print(layer, m, {name: round(row['median_us'], 2) for name, row in result['results'].items()}, flush=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
