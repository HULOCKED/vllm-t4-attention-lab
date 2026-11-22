"""Replay full Qwen Decode on local CUDA with split and fused paged cache writes."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys
from types import MethodType

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from qwen_mma_serving import decode_workload

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernels.rope_kv_decode import run_rope_kv


class DecodeGraph:
    def __init__(self, model, table, capacity, fused):
        self.position = torch.zeros(1, device='cuda', dtype=torch.int64)
        self.token = torch.zeros_like(self.position)
        self.slots = torch.arange(capacity, device='cuda')
        self.layers = model.model.layers
        self.attention = [layer.self_attn.forward for layer in self.layers]
        self.pages = [torch.zeros((capacity // 16, 16, 2, 128), device='cuda',
                                  dtype=torch.float16) for _ in self.layers]
        self.capacity = capacity

        def bind(attention, pages):
            keys, values = pages.split(64, dim=-1)
            history_k, history_v = (t.view(capacity, 2, 64).transpose(0, 1).unsqueeze(0)
                                    for t in (keys, values))
            weight = torch.cat((attention.q_proj.weight, attention.k_proj.weight, attention.v_proj.weight))
            bias = torch.cat((attention.q_proj.bias, attention.k_proj.bias, attention.v_proj.bias))

            def forward(module, hidden_states, **kwargs):
                qkv = F.linear(hidden_states, weight, bias).view(1, 1152)
                if fused:
                    run_rope_kv(qkv, self.position, self.position, table, qkv, keys, values)
                else:
                    run_rope_kv(qkv, self.position, self.position, table, qkv, keys, values, write_cache=False)
                    run_rope_kv(qkv, self.position, self.position, table, qkv, keys, values, write_rope=False)
                query = qkv[:, :896].view(1, 14, 1, 64)
                mask = (self.slots <= self.position).view(1, 1, 1, capacity)
                output = F.scaled_dot_product_attention(query, history_k, history_v, attn_mask=mask,
                                                        scale=module.scaling, enable_gqa=True)
                return module.o_proj(output.reshape(1, 1, 896)), None

            return MethodType(forward, attention)

        # Captured graphs retain pointers to the packed projection weights.
        self.paged_forward = [bind(layer.self_attn, pages) for layer, pages in zip(self.layers, self.pages)]
        for layer, patched in zip(self.layers, self.paged_forward):
            layer.self_attn.forward = patched

        def decode():
            hidden = model.model.embed_tokens(self.token.view(1, 1))
            for layer in self.layers:
                hidden = layer(hidden, use_cache=False)[0]
            return model.lm_head(model.model.norm(hidden)).view(-1)

        try:
            decode()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.logits = decode()
                self.token.copy_(self.logits.argmax().view(1))
                self.position.add_(1)
        finally:
            for layer, original in zip(self.layers, self.attention):
                layer.self_attn.forward = original

    def reset(self, past, token):
        prefix_len = past[0][0].size(2)
        self.position.fill_(prefix_len)
        self.token.copy_(token)
        for pages, (key, value) in zip(self.pages, past, strict=True):
            pages.zero_()
            for cache, states in zip(pages.split(64, dim=-1), (key, value), strict=True):
                cache.view(self.capacity, 2, 64)[:prefix_len].copy_(states[0].transpose(0, 1))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--workload', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=32)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    model = AutoModelForCausalLM.from_pretrained(
        args.snapshot, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation='sdpa').eval().cuda()
    config = model.config
    if (config.hidden_size, config.num_attention_heads, config.num_key_value_heads,
            config.num_hidden_layers) != (896, 14, 2, 24) or config.use_sliding_window:
        raise ValueError('Expected Qwen2.5-0.5B full attention')
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    groups = decode_workload(args.workload, smoke=False)
    prompts = []
    for name, requests in groups.items():
        for request in requests[:4]:
            prompt = request['prompt']
            if isinstance(prompt, str):
                prompt = tokenizer.encode(prompt, add_special_tokens=False)
            prompts.append((name, request['index'], torch.tensor([prompt], device='cuda')))
    capacity = max(tokens.numel() + args.steps for _, _, tokens in prompts)
    capacity = (capacity + 15) // 16 * 16
    angles = torch.arange(capacity, device='cuda')[:, None] * model.model.rotary_emb.inv_freq
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).half()
    baseline = DecodeGraph(model, table, capacity, fused=False)
    candidate = DecodeGraph(model, table, capacity, fused=True)
    rows = []
    for group, index, prompt in prompts:
        prefill = model(prompt, use_cache=True, logits_to_keep=1)
        initial = prefill.logits[0, -1].argmax().view(1)
        past = prefill.past_key_values.to_legacy_cache()
        for trial in (baseline, candidate):
            trial.reset(past, initial)
        logit_diff = torch.zeros((), device='cuda', dtype=torch.int64)
        token_diff = torch.zeros_like(logit_diff)
        for _ in range(args.steps):
            baseline.graph.replay()
            candidate.graph.replay()
            logit_diff += (baseline.logits.view(torch.int16) != candidate.logits.view(torch.int16)).sum()
            token_diff += (baseline.token != candidate.token).sum()
        cache_diff = sum(int((a.view(torch.int16) != b.view(torch.int16)).sum())
                         for a, b in zip(baseline.pages, candidate.pages, strict=True))
        row = dict(group=group, index=index, prompt_tokens=prompt.numel(), steps=args.steps,
                   logits_bit_mismatches=int(logit_diff), token_mismatches=int(token_diff),
                   cache_bit_mismatches=cache_diff)
        times = {'split': [], 'fused': []}
        trials = [('split', baseline), ('fused', candidate)]
        for iteration in range(4):
            for label, trial in (trials if iteration % 2 == 0 else reversed(trials)):
                trial.reset(past, initial)
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(args.steps):
                    trial.graph.replay()
                end.record()
                end.synchronize()
                times[label].append(begin.elapsed_time(end) * 1000 / args.steps)
        row['graph_us_per_token'] = times
        rows.append(row)
        print(json.dumps(row), flush=True)

    passed = all(not (row['logits_bit_mismatches'] or row['token_mismatches'] or row['cache_bit_mismatches'])
                 for row in rows)
    report = dict(status='PASS' if passed else 'FAIL', gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, capacity=capacity, cases=rows,
                  median_graph_us_per_token={arm: median(value for row in rows
                                                        for value in row['graph_us_per_token'][arm])
                                             for arm in ('split', 'fused')})
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if not passed:
        raise SystemExit('Decode equality failed')


if __name__ == '__main__':
    main()
