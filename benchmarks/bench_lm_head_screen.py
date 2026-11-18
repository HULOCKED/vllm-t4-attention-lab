"""Benchmark bounded INT8 screening of greedy LM-head output on one GPU."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
import triton
import triton.language as tl

from bench_lm_head_triton import K, N, bench


DECODE_PROMPTS = (
    'Explain how a bicycle stays upright in three short paragraphs.',
    '用中文写一篇介绍候鸟迁徙的科普短文。',
    'Write an annotated Python function that merges two sorted arrays.',
    'List the steps for making a tomato and lentil soup for four people.',
    'Describe the differences between SRAM and DRAM, with examples.',
    'Translate into English and explain the word order: 春风吹绿了江南。',
    'Continue this story: When the last train left, Mira found a small key.',
    'Solve this step by step: a tank fills in six hours and drains in nine.',
)


@triton.jit
def _score_bounds(X, Q, SCALE, RADIUS, X_NORM, LOW, HIGH, N: tl.constexpr,
                  K: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_K)
    x = tl.load(X + cols, cols < K, 0).to(tl.float32)
    weights = tl.load(Q + rows[:, None] * K + cols[None, :],
                      (rows[:, None] < N) & (cols[None, :] < K), 0).to(tl.float32)
    scale = tl.load(SCALE + rows, rows < N, 0)
    radius = tl.load(RADIUS + rows, rows < N, 0)
    dot = tl.sum(weights * x[None, :], 1) * scale
    error = tl.load(X_NORM) * radius
    tl.store(LOW + rows, dot - error, rows < N)
    tl.store(HIGH + rows, dot + error, rows < N)


@triton.jit
def _refine_bounds(X, W, X_NORM, RADIUS, THRESHOLD, LOW, HIGH, N: tl.constexpr,
                   K: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    upper = tl.load(HIGH + rows, rows < N, float('-inf')).to(tl.float32)
    eligible = (rows < N) & (upper >= tl.load(THRESHOLD))
    lower = tl.full((BLOCK_R,), float('-inf'), tl.float32)
    if tl.sum(eligible.to(tl.int32), 0) > 0:
        cols = tl.arange(0, BLOCK_K)
        x = tl.load(X + cols, cols < K, 0).to(tl.float32)
        w = tl.load(W + rows[:, None] * K + cols[None, :],
                    eligible[:, None] & (cols[None, :] < K), 0).to(tl.float32)
        score = tl.sum(w * x[None, :], 1)
        margin = tl.load(X_NORM) * tl.load(RADIUS + rows, eligible, 0)
        lower = tl.where(eligible, score - margin, lower)
        upper = tl.where(eligible, score + margin, upper)
    tl.store(LOW + rows, lower, rows < N)
    tl.store(HIGH + rows, upper, rows < N)


def prepare_weights(weight):
    quantized = torch.empty_like(weight, dtype=torch.int8)
    scales = torch.empty(len(weight), device=weight.device)
    radii = torch.empty_like(scales)
    exact_radii = torch.empty_like(scales)
    for begin in range(0, len(weight), 4096):
        block = weight[begin:begin + 4096].double()
        scale = (block.abs().amax(dim=1) / 127).float()
        scale = scale.masked_fill(scale == 0, 1)
        q = (block / scale[:, None]).round().clamp_(-127, 127).to(torch.int8)
        approx = q.double() * scale[:, None]
        residual = (block - approx).norm(dim=1)
        # Wider than the FP32 dot-product rounding bound for 896 terms.
        exact_slack = 0.0002 * block.norm(dim=1) + 1e-12
        slack = exact_slack + 0.0002 * approx.norm(dim=1)
        end = begin + len(block)
        quantized[begin:end], scales[begin:end], radii[begin:end] = q, scale, residual + slack
        exact_radii[begin:end] = exact_slack
    return quantized, scales, radii, exact_radii


def screen(x, weight, prepared, block_rows):
    q, scale, radius, exact_radius = prepared
    n, k = q.shape
    low = torch.empty(n, dtype=torch.float16, device=x.device)
    high = torch.empty_like(low)
    # FP64 avoids underestimating the norm through an FP32 reduction.
    norm = (1.0001 * x.double().norm()).float()
    _score_bounds[(triton.cdiv(n, block_rows),)](
        x, q, scale, radius, norm, low, high, n, k, block_rows, triton.next_power_of_2(k), num_warps=4)
    threshold = low.max()
    _refine_bounds[(triton.cdiv(n, block_rows),)](
        x, weight, norm, exact_radius, threshold, low, high, n, k, block_rows, triton.next_power_of_2(k), num_warps=4)
    lower, winner = low.max(dim=0)
    upper, indices = high.topk(2)
    other = torch.where(indices[0] == winner, upper[1], upper[0])
    certified = torch.isfinite(norm) & torch.isfinite(lower) & torch.isfinite(other) & (lower > other)
    return winner, certified


def greedy(x, weight, prepared, block_rows):
    winner, certified = screen(x, weight, prepared, block_rows)
    return winner if bool(certified) else (x @ weight.t()).argmax()


@torch.inference_mode()
def collect_decode_inputs(snapshot, steps):
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa'
    ).eval().cuda()
    inputs = []

    def capture_decode_row(_module, _args, output):
        hidden = output.last_hidden_state
        if hidden.shape[1] == 1:
            inputs.append(hidden[0].detach().clone())

    handle = model.model.register_forward_hook(capture_decode_row)
    try:
        for prompt in DECODE_PROMPTS:
            prompt_ids = tokenizer.apply_chat_template(
                [{'role': 'user', 'content': prompt}], add_generation_prompt=True, return_tensors='pt'
            ).cuda()
            model.generate(input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids),
                           do_sample=False, temperature=1.0, top_p=1.0, top_k=50,
                           min_new_tokens=steps + 1, max_new_tokens=steps + 1)
    finally:
        handle.remove()
    if len(inputs) != len(DECODE_PROMPTS) * steps:
        raise RuntimeError(f'Unexpected number of Decode rows: {len(inputs)}')
    return torch.stack(inputs), transformers_version


def timed_token(fn):
    begin = perf_counter()
    token = fn()
    torch.cuda.synchronize()
    return token, (perf_counter() - begin) * 1e6


def latency_summary(samples):
    return dict(mean_us=mean(samples), p50_us=median(samples),
                p95_us=sorted(samples)[math.ceil(0.95 * len(samples)) - 1])


def load_qwen_weight(path):
    with path.open('rb') as checkpoint:
        header_size = int.from_bytes(checkpoint.read(8), 'little')
        tensor = json.loads(checkpoint.read(header_size))['model.embed_tokens.weight']
        if tensor['shape'] != [N, K] or tensor['dtype'] != 'BF16':
            raise ValueError('Unexpected tied Qwen weight shape or dtype')
        begin, end = tensor['data_offsets']
        checkpoint.seek(8 + header_size + begin)
        data = bytearray(checkpoint.read(end - begin))
    return torch.frombuffer(data, dtype=torch.bfloat16).reshape(N, K).to(device='cuda', dtype=torch.float16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, help='Pinned Qwen safetensors checkpoint')
    parser.add_argument('--decode-snapshot', type=Path, help='Local Qwen snapshot; collect real Decode hidden states')
    parser.add_argument('--decode-steps', type=int, default=32, help='Decode rows collected per prompt')
    parser.add_argument('--inputs', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.inputs <= 0 or args.decode_steps <= 0:
        parser.error('--inputs and --decode-steps must be positive')
    if args.decode_snapshot is not None:
        if args.model is not None:
            parser.error('Supply either --model or --decode-snapshot')
        args.model = args.decode_snapshot / 'model.safetensors'
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if args.model:
        weight = load_qwen_weight(args.model)
    else:
        weight = torch.randn((N, K), dtype=torch.float16, device='cuda')
    transformers_version = None
    if args.decode_snapshot is None:
        inputs = torch.randn((args.inputs, 1, K), dtype=torch.float16, device='cuda')
    else:
        inputs, transformers_version = collect_decode_inputs(args.decode_snapshot, args.decode_steps)
        print(f'Captured {len(inputs)} Decode rows from {len(DECODE_PROMPTS)} prompts', flush=True)
    prepared = prepare_weights(weight)
    outputs = []
    for block_rows in (8, 16, 32):
        certified_count = 0
        first_certified = first_uncertain = None
        baseline_times = []
        candidate_times = []
        # Compile and warm up both complete token paths before measuring.
        for _ in range(10):
            (inputs[0] @ weight.t()).argmax()
            greedy(inputs[0], weight, prepared, block_rows)
        torch.cuda.synchronize()
        for index, x in enumerate(inputs):
            def baseline():
                return (x @ weight.t()).argmax()

            def candidate():
                return greedy(x, weight, prepared, block_rows)

            # Compare the same hidden row and alternate which path runs first.
            if index % 2 == 0:
                expected, baseline_us = timed_token(baseline)
                actual, candidate_us = timed_token(candidate)
            else:
                actual, candidate_us = timed_token(candidate)
                expected, baseline_us = timed_token(baseline)
            if int(actual) != int(expected):
                raise RuntimeError(f'Token mismatch at input {index}')
            baseline_times.append(baseline_us)
            candidate_times.append(candidate_us)
            winner, certified = screen(x, weight, prepared, block_rows)
            if bool(certified):
                if int(winner) != int(expected):
                    raise RuntimeError(f'Certification mismatch at input {index}')
                certified_count += 1
                if first_certified is None:
                    first_certified = x
            elif first_uncertain is None:
                first_uncertain = x
        x = inputs[0]
        result = dict(block_rows=block_rows, inputs=len(inputs), certified=certified_count,
                      baseline_us=bench(lambda: (x @ weight.t()).argmax()),
                      screening_us=bench(lambda: screen(x, weight, prepared, block_rows)),
                      baseline_wall=latency_summary(baseline_times),
                      candidate_wall=latency_summary(candidate_times))
        if first_certified is not None:
            result['accept_us'] = bench(lambda: greedy(first_certified, weight, prepared, block_rows))
        if first_uncertain is not None:
            result['fallback_us'] = bench(lambda: greedy(first_uncertain, weight, prepared, block_rows))
        if int(greedy(torch.zeros_like(x), weight, prepared, block_rows)) != 0:
            raise RuntimeError('Zero input must fall back to the first tied ID')
        outputs.append(result)
        print(result, flush=True)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  seed=args.seed, real_weight=bool(args.model), inputs=len(inputs),
                  input_source='transformers_decode' if args.decode_snapshot else 'synthetic',
                  transformers=transformers_version,
                  decode_prompts=len(DECODE_PROMPTS) if args.decode_snapshot else None,
                  results=outputs)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
