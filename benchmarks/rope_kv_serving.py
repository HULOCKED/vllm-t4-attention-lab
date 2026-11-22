"""A/B/A for fused RoPE and KV writes in the pinned Qwen Decode service."""

import argparse
from bisect import bisect_left
import difflib
from functools import lru_cache
import gzip
from importlib.metadata import distribution, version
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import traceback

from qwen_mma_serving import (
    SOURCE, SOURCE_SHA256, compare_timings, decode_workload, run_decode_aba, write_model_overlay,
)

MARKER = 'ROPE_KV_DECODE_ACTIVE'
ATTENTION_FILES = {
    'forward_context.py':
        'b0329d052897f747bf0c1d9c7c55a9cff678e18cbaa2c0ce1aa4203dc333d9bc',
    'model_executor/layers/attention/attention.py':
        'fa7e230d013378768d7c8c1ab86b8f305f308d21f16a28a0bcff5bf63029092f',
    'model_executor/layers/rotary_embedding/base.py':
        'c81804498f08f072356a26b41967f211475df2694dabf5da9f488c074d1fdef5',
    'v1/attention/backends/triton_attn.py':
        'dfed59848e0cdf4aecb5dd3215db893f441e9da9f547b3851088554320003bf6',
    'v1/attention/ops/triton_reshape_and_cache_flash.py':
        'c04f325a7de8176462d7028dd28dad4fd7a2c3917556439fd245ea3a22621812',
}
ORIGINAL = '''        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
'''
FUSED = '''        attn_output = None
        if not self.qk_norm and not self.dual_chunk_attention_config and qkv.shape == (1, 1152):
            from rope_kv_serving import try_fused_attention

            attn_output = try_fused_attention(qkv, q, positions, self.rotary_emb, self.attn, __file__)
        if attn_output is None:
            q, k = self.rotary_emb(positions, q, k)
            attn_output = self.attn(q, k, v)
'''


def patch_model(original):
    from hashlib import sha256

    if sha256(original).hexdigest() != SOURCE_SHA256:
        raise RuntimeError('Unexpected pinned Qwen2 source')
    source = original.decode('utf-8')
    if source.count(ORIGINAL) != 1:
        raise RuntimeError('Expected one Qwen2 attention call site')
    modified = source.replace(ORIGINAL, FUSED)
    compile(modified, SOURCE.name, 'exec')
    return modified


@lru_cache(maxsize=1)
def announce(source_path):
    print(MARKER, Path(source_path).parents[3], flush=True)


def try_fused_attention(qkv, query, positions, rotary, attention, source_path):
    import torch
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm.v1.attention.backend import AttentionType
    from kernels.rope_kv_decode import run_rope_kv

    if (not qkv.is_cuda or qkv.dtype != torch.float16 or not qkv.is_contiguous()
            or positions.shape != (1,) or positions.dtype != torch.int64
            or positions.device != qkv.device
            or torch.compiler.is_compiling() or not is_forward_context_available()
            or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
            or attention.attn_backend.get_name() != 'TRITON_ATTN'
            or attention.attn_backend.forward_includes_kv_cache_update
            or attention.attn_type != AttentionType.DECODER
            or attention.kv_sharing_target_layer_name is not None
            or attention.kv_cache_dtype != 'auto' or attention.query_quant is not None
            or type(rotary).__name__ != 'RotaryEmbedding'
            or not rotary.is_neox_style or rotary.rotary_dim != 64 or rotary.use_flashinfer):
        return None

    metadata, layer, cache, slots = get_attention_context(attention.layer_name)
    if (layer is not attention or metadata is None or metadata.max_query_len != 1
            or metadata.num_actual_tokens != 1 or slots is None or slots.shape != (1,)
            or slots.dtype not in (torch.int32, torch.int64) or slots.device != qkv.device
            or cache.device != qkv.device or cache.dtype != torch.float16
            or cache.ndim != 4 or cache.shape[1:] != (2, 16, 128) or cache.size(0) == 0
            or cache.stride() != (4096, 128, 256, 1)):
        return None
    table = rotary._match_cos_sin_cache_dtype(query)
    if table.ndim != 2 or table.shape[1] != 64 or not table.is_contiguous():
        return None

    keys, values = cache.transpose(1, 2).split(64, dim=-1)
    run_rope_kv(qkv, positions, slots, table, qkv, keys, values)
    announce(source_path)
    # The separate KV update is skipped for absent K/V. Triton Decoder reads
    # the paged cache, and the stream preserves order in the captured graph.
    return attention(query, None, None)


def trace_summary(trace_path):
    from bench_serving_decode_gaps import STEP

    with gzip.open(trace_path, 'rt', encoding='utf-8') as stream:
        events = json.load(stream)['traceEvents']
    kernels = sorted((e for e in events if e.get('cat') == 'kernel'), key=lambda e: e['ts'])
    timestamps = [e['ts'] for e in kernels]
    steps = []
    for event in events:
        if event.get('cat') != 'gpu_user_annotation' or event['name'] != STEP:
            continue
        start = event['ts']
        end = start + event['dur']
        launched = kernels[bisect_left(timestamps, start):bisect_left(timestamps, end)]
        fused = [k for k in launched if '_rotate_and_cache' in k['name']]
        rope = [k for k in launched if 'rotary_embedding_kernel' in k['name']]
        cache = [k for k in launched if 'reshape_and_cache_kernel_flash' in k['name']]
        projection = [k for k in launched if 'gemv2T_kernel_val' in k['name']
                      and k.get('args', {}).get('grid') == [1216, 1, 1]]
        steps.append(dict(fused=len(fused), rope=len(rope), cache=len(cache),
                          graph_fused=sum(bool(k.get('args', {}).get('graph id')) for k in fused),
                          gate_up=len(projection), duration_us=event['dur'],
                          rope_kv_us=sum(k['dur'] for k in fused + rope + cache)))
    return dict(steps=steps,
                graph_launches=sum(e.get('name') == 'cudaGraphLaunch' for e in events),
                decode_median_us=median(s['duration_us'] for s in steps) if steps else None,
                rope_kv_median_us=median(s['rope_kv_us'] for s in steps) if steps else None,
                prefill_has_fused=any('_rotate_and_cache' in k['name'] and not k.get('args', {}).get('graph id')
                                     for k in kernels))


def check_trace(record, fused):
    expected = (24, 0, 0, 24) if fused else (0, 24, 24, 0)
    return (record['graph_launches'] == len(record['steps']) == 8
            and not record['prefill_has_fused']
            and all(s['gate_up'] == 24 and
                    (s['fused'], s['rope'], s['cache'], s['graph_fused']) == expected
                    for s in record['steps']))


def main():
    import torch
    from run_serving_stage1 import BASE_SOURCE_SHA256, COMMIT, archive_run, digest, save_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workload', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8056)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    packages = {name: version(name) for name in ('vllm', 'torch', 'triton')}
    report = dict(status='FAIL', packages=packages, gpu=torch.cuda.get_device_name(), smoke=args.smoke)
    try:
        if torch.cuda.get_device_capability() != (7, 5) or 'be09292f0' not in packages['vllm']:
            raise RuntimeError('Expected T4 and pinned official vLLM')
        installed = distribution('vllm')
        direct_url = json.loads(installed.read_text('direct_url.json') or '{}')
        if f'https://wheels.vllm.ai/{COMMIT}/' not in direct_url.get('url', ''):
            raise RuntimeError('Unexpected vLLM wheel provenance')
        pinned = {SOURCE.as_posix(): SOURCE_SHA256, **ATTENTION_FILES,
                  'v1/attention/ops/triton_unified_attention.py': BASE_SOURCE_SHA256}
        checks = {installed.locate_file('vllm/' + name): sha for name, sha in pinned.items()}
        for path, expected in checks.items():
            if digest(path.read_bytes()) != expected:
                raise RuntimeError(f'Source differs from pinned commit: {path}')
        source = installed.locate_file('vllm/' + SOURCE.as_posix())
        original = source.read_bytes()
        modified = patch_model(original)
        patch = difflib.unified_diff(original.decode().splitlines(keepends=True),
                                     modified.splitlines(keepends=True),
                                     fromfile='a/' + SOURCE.as_posix(), tofile='b/' + SOURCE.as_posix())
        (args.output / 'qwen2.patch').write_text(''.join(patch), encoding='utf-8')
        groups = decode_workload(args.workload, args.smoke)
        save_json(args.output / 'workload.json', groups)
        with TemporaryDirectory(prefix='rope_kv_', dir=args.output.parent) as temp:
            module = Path(__file__).resolve()
            modules = {module.name: module, 'kernels': module.parents[1] / 'kernels',
                       'qwen_mma_serving.py': module.with_name('qwen_mma_serving.py')}
            overlay = write_model_overlay(source, Path(temp), modified, modules)
            arms = run_decode_aba(groups, args.output, args.port, overlay, marker=MARKER,
                                  analyze_trace=trace_summary, log_prefix='ROPE_KV')
        trace_ok = all(check_trace(trial['trace'], arm == 'B') for arm, trial in arms.items())
        outputs_ok = all(not result['mismatches'] for arm in arms.values() for result in arm['groups'].values())
        intact = all(digest(path.read_bytes()) == expected for path, expected in checks.items())
        report.update(arms=arms, timing=compare_timings(arms), trace_ok=trace_ok,
                      outputs_identical=outputs_ok, source_unchanged=intact,
                      status='PASS' if trace_ok and outputs_ok and intact else 'FAIL')
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        save_json(args.output / 'report.json', report)
        archive_run(args.output)


if __name__ == '__main__':
    main()
