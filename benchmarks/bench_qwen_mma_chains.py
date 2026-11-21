"""Measure the accuracy and cost of independent register accumulators in Qwen gate/up."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F

from bench_lm_head_traffic import GRAPH_CALLS, REPLAYS, elapsed_us, graph_for
from bench_qwen_gate_up_native import NativeKernels, compile_cuda
from bench_qwen_gate_up_swiglu import weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(1025)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.empty(1, device='cuda')
    major, minor = torch.cuda.get_device_capability()
    arch = f'sm_{major}{minor}'
    source = Path(__file__).resolve().parents[1] / 'kernels/qwen_swiglu_mma.cu'
    chain_counts = (1, 2, 4, 8)
    kernels = {count: NativeKernels(compile_cuda(source, arch, mma_chains=count)[0])
               for count in chain_counts}
    results = {count: dict(vs_stock=0, vs_fp64=0, timings=[]) for count in kernels}
    stock_vs_fp64 = 0
    elements = 0

    for layer in (0, 12, 23):
        weight = weights(args.snapshot, layer)
        exact_weight = weight.double()
        packed = weight.reshape(2, 4864, 112, 8).permute(2, 0, 1, 3).contiguous()
        x = torch.empty(1, 896, device='cuda', dtype=torch.float16)
        gate_up = x.new_full((1, 9728), float('nan'))
        fused, separate = x.new_empty((1, 4864)), x.new_empty((1, 4864))
        projections = {n: native.projection(x, packed, gate_up) for n, native in kernels.items()}
        activations = {n: native.epilogue(gate_up, separate) for n, native in kernels.items()}
        fused_ops = {n: native.operation(x, packed, fused, 8, 1, 'packed')
                     for n, native in kernels.items()}

        for _ in range(6):
            x.copy_(torch.randn_like(x))
            stock = F.linear(x, weight)
            reference = F.linear(x.double(), exact_weight).half()
            stock_vs_fp64 += int((stock != reference).sum())
            elements += reference.numel()
            for count in chain_counts:
                projections[count]()
                activations[count]()
                fused_ops[count]()
                if not torch.isfinite(gate_up).all() or not torch.equal(fused.view(torch.int16), separate.view(torch.int16)):
                    raise RuntimeError(f'Separate and fused paths differ at layer {layer} with {count} accumulators')
                results[count]['vs_stock'] += int((gate_up != stock).sum())
                results[count]['vs_fp64'] += int((gate_up != reference).sum())

        graphs = {n: graph_for(op) for n, op in fused_ops.items()}
        samples = {count: [] for count in chain_counts}
        for offset in range(5):
            shift = offset % len(chain_counts)
            for count in chain_counts[shift:] + chain_counts[:shift]:
                samples[count].append(elapsed_us(graphs[count].replay, REPLAYS) / GRAPH_CALLS)
        for count in chain_counts:
            results[count]['timings'].append(dict(layer=layer, median_us=median(samples[count]),
                                                  round_means_us=samples[count]))

    report = dict(gpu=torch.cuda.get_device_name(), arch=arch, torch=torch.__version__,
                  input_source='synthetic_fp16', elements=elements, stock_vs_fp64=stock_vs_fp64,
                  variants=results)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
