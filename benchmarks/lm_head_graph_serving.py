"""Validate a standalone greedy LM-head CUDA graph in pinned vLLM MRV2."""

import argparse
import difflib
import gzip
from importlib.metadata import distribution, version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from qwen_mma_serving import (
    SOURCE, SOURCE_SHA256, compare_timings, decode_workload, run_decode_aba,
    write_model_overlay,
)


RUNNER = Path('v1/worker/gpu/model_runner.py')
RUNNER_SHA256 = '968e158df9fe3a68616fbb8d16cdba5b606aa983380e4b38890b0b163d033e6b'
MARKER = 'LM_HEAD_GRAPH_OVERLAY'
ACTIVE = 'LM_HEAD_GRAPH_ACTIVE'
PREFIX = 'LM_HEAD_GRAPH_SERVING'
PROFILE = '    def profile_run(self, randomize_inputs: bool = False) -> None:\n'
PROJECT = '            logits = self.model_state.compute_sample_logits(sample_hidden_states)\n'


def patch_runner(original, enabled):
    from hashlib import sha256

    if sha256(original).hexdigest() != RUNNER_SHA256:
        raise RuntimeError('Unexpected pinned MRV2 source')
    source = original.decode('utf-8')
    if source.count(PROFILE) != 1 or source.count(PROJECT) != 1:
        raise RuntimeError('Expected one initialization and one local logits call site')
    initialize = f'''        from lm_head_graph_serving import initialize

        initialize(self, __file__, enabled={enabled!r})
'''
    replacement = '''            from lm_head_graph_serving import try_sample

            result = try_sample(self, sample_hidden_states, input_batch, grammar_output)
            if result is not None:
                return result, result.num_sampled, result.num_rejected
'''
    source = source.replace(PROFILE, PROFILE + initialize)
    if enabled:
        source = source.replace(PROJECT, replacement + PROJECT)
    compile(source, RUNNER.name, 'exec')
    return source


def eligible_request(sampler, batch, grammar_output):
    if (grammar_output is not None or batch.has_prefill
            or batch.num_reqs != 1 or batch.num_draft_tokens != 0
            or batch.num_scheduled_tokens.tolist() != [1]
            or batch.idx_mapping_np.shape != (1,) or batch.cu_num_logits_np.tolist() != [0, 1]
            or sampler.compute_nans or sampler.return_sampling_mask
            or sampler.trace_replay_state is not None):
        return False
    key = batch.idx_mapping_np
    i = key[0]
    state = sampler.sampling_states
    return (
        not sampler.needs_logits_processing[i] and state.temperature.np[i] == 0
        and state.top_k.np[i] == state.vocab_size and state.top_p.np[i] == 1
        and state.min_p.np[i] == 0 and sampler.get_logprobs_dims(key) is None
    )


def initialize(runner, source, *, enabled):
    import torch

    # A1, B, and A2 all use the same FP32 accumulation policy as the bounds test.
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    print(MARKER, Path(source).parents[len(RUNNER.parts)], flush=True)
    if not enabled or getattr(runner, '_lm_head_graph', None) is not None:
        return
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from bench_lm_head_screen import prepare_weights, screen_block_reduce

    model, sampler, parallel = runner.model, runner.sampler, runner.parallel_config
    if (type(model) is not Qwen2ForCausalLM or type(sampler) is not Sampler
            or model.quant_config is not None or runner.lora_config
            or runner.speculative_config is not None or runner.batch_sharder is not None
            or runner.pcp_manager is not None or runner.use_dcp
            or runner.model_config.enable_sleep_mode or runner.model_config.logits_processors
            or (parallel.tensor_parallel_size, parallel.pipeline_parallel_size,
                parallel.data_parallel_size) != (1, 1, 1)
            or not hasattr(torch.cuda.CUDAGraph, 'begin_capture_to_if_node')):
        raise RuntimeError('Candidate requires pinned single-GPU, unquantized Qwen MRV2')

    head, process = model.lm_head, model.logits_processor
    weight = head.weight
    if (type(head.quant_method) is not UnquantizedEmbeddingMethod
            or process.logits_as_input or process.scale != 1 or process.soft_cap is not None
            or process.head_dtype not in (None, torch.float16)
            or process.org_vocab_size != 151936 or process.vocab_size != 151936
            or weight.shape != (151936, 896) or weight.dtype != torch.float16
            or not weight.is_cuda or not weight.is_contiguous()
            or torch.cuda.get_device_capability(weight.device) != (7, 5)):
        raise RuntimeError('Candidate requires the validated FP16 projection on T4')

    prepared = prepare_weights(weight)
    hidden = weight.new_zeros((1, weight.size(1)))
    index = torch.zeros(1, device=weight.device, dtype=torch.int32)
    temp = torch.zeros(1, device=weight.device, dtype=torch.float32)
    seed = torch.zeros(1, device=weight.device, dtype=torch.int64)

    def native_token():
        # As in the pinned sampler, temperature zero reduces to greedy and
        # neither seed nor position affects the result.
        logits = runner.model_state.compute_sample_logits(hidden)
        return gumbel_sample(logits, index, temp, seed, index,
                             apply_temperature=False, is_drafting=False,
                             use_fp64=sampler.use_fp64_gumbel)

    native_token()
    screen_block_reduce(hidden, weight, prepared, 16)
    torch.cuda.synchronize(weight.device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        token, certified = screen_block_reduce(hidden, weight, prepared, 16)
        graph.begin_capture_to_if_node(torch.logical_not(certified))
        try:
            token.view(1).copy_(native_token())
        finally:
            graph.end_capture_to_conditional_node()
    # The all-zero hidden row must invoke native sampling and preserve its
    # tie-break. Retain the packed weights and all static inputs for replay.
    graph.replay()
    if token.item() != native_token().item() or bool(certified):
        raise RuntimeError('Captured native tie fallback failed')
    runner._lm_head_graph = (graph, hidden, token, prepared, index, temp, seed, certified)
    print('LM_HEAD_GRAPH_READY', sum(v.numel() * v.element_size() for v in prepared), flush=True)


def try_sample(runner, sample_hidden, batch, grammar_output):
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    state = getattr(runner, '_lm_head_graph', None)
    if state is None or not eligible_request(runner.sampler, batch, grammar_output):
        return None
    graph, hidden, token, *_ = state
    if sample_hidden.shape != hidden.shape or sample_hidden.dtype != hidden.dtype or sample_hidden.device != hidden.device:
        return None
    hidden.copy_(sample_hidden)
    graph.replay()
    # The vLLM async output consumer can outlive the next sampler invocation.
    # Give it owned storage instead of exposing the next replay's output slot.
    sampled = token.view(1, 1).clone()
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        batch.seq_lens.new_ones(batch.num_reqs), batch.seq_lens, batch.cu_num_logits,
        batch.idx_mapping, runner.req_states.prefill_len.gpu,
    )
    if not getattr(runner, '_lm_head_graph_logged', False):
        print(ACTIVE, flush=True)
        runner._lm_head_graph_logged = True
    return SamplerOutput(sampled_token_ids=sampled, logprobs_tensors=None, num_nans=None,
                         num_sampled=num_sampled, num_rejected=num_rejected,
                         sampling_mask_tensors=None)


def trace_summary(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        events = json.load(stream)['traceEvents']
    kernels = [e for e in events if e.get('cat') == 'kernel']
    scores = [e for e in kernels if '_score_bounds' in e['name']]
    vocab = [e for e in kernels if 'gemvx' in e['name'] and e.get('args', {}).get('grid') == [9496, 1, 1]]
    return dict(scans=len(scores), scans_in_graph=sum(bool(e.get('args', {}).get('graph id')) for e in scores),
                cuBLAS_vocab=len(vocab), cuBLAS_vocab_us=sum(e['dur'] for e in vocab),
                graph_launches=sum(e['name'] == 'cudaGraphLaunch' for e in events))


def protected_request(request, port, target, arm, trace_root):
    from bench_serving_stream import send_request
    from run_serving_stage1 import capture, save_json

    output = {}

    def run():
        output.update(send_request(request, port, f'{arm}-logprobs', time.perf_counter_ns(), top_logprobs=5))

    captures = capture(port, trace_root, run)
    traced = trace_summary(next(p for p in captures if p.name.startswith('rank0.')))
    save_json(target / 'protected_logprobs.json', dict(trace=traced, request=output))
    return dict(trace=traced, tokens=output['output_token_ids'],
                top_logprobs=output['top_logprobs'])


def make_overlay(source, directory, enabled):
    edited = patch_runner(source.read_bytes(), enabled)
    modules = ('lm_head_graph_serving.py', 'qwen_mma_serving.py',
               'bench_lm_head_screen.py', 'bench_lm_head_triton.py')
    overlay = write_model_overlay(source, directory, edited,
                                  {m: Path(__file__).resolve().with_name(m) for m in modules},
                                  relative=RUNNER)
    patch = difflib.unified_diff(source.read_text(encoding='utf-8').splitlines(keepends=True),
                                 edited.splitlines(keepends=True), 'pinned/' + str(RUNNER), 'trial/' + str(RUNNER))
    return overlay, ''.join(patch)


def checked_installation():
    import torch
    from run_serving_stage1 import COMMIT, digest

    installed = distribution('vllm')
    provenance = json.loads(installed.read_text('direct_url.json') or '{}')
    if (torch.cuda.get_device_capability() != (7, 5) or version('torch') != '2.14.0+cu130'
            or f'https://wheels.vllm.ai/{COMMIT}/' not in provenance.get('url', '')):
        raise RuntimeError('Expected official pinned vLLM wheel, PyTorch cu130, and SM75')
    source = installed.locate_file('vllm/' + RUNNER.as_posix())
    paths = {source: RUNNER_SHA256, installed.locate_file('vllm/' + SOURCE.as_posix()): SOURCE_SHA256}
    if any(digest(p.read_bytes()) != expected for p, expected in paths.items()):
        raise RuntimeError('Installed runner or model differs from pinned input')
    return source, paths


def main():
    import os
    import torch
    from run_serving_stage1 import archive_run, digest, save_json

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--workload', required=True, type=Path)
    cli.add_argument('--port', type=int, default=8067)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '1'
    args.output.mkdir(parents=True)
    report = dict(status='FAIL', smoke=args.smoke, gpu=torch.cuda.get_device_name(),
                  packages={name: version(name) for name in ('vllm', 'torch', 'triton')})
    try:
        source, paths = checked_installation()
        groups = decode_workload(args.workload, args.smoke)
        save_json(args.output / 'workload.json', groups)
        with TemporaryDirectory(prefix='lm_head_graph_overlay_') as tmp:
            base, base_patch = make_overlay(source, Path(tmp) / 'base', enabled=False)
            candidate, candidate_patch = make_overlay(source, Path(tmp) / 'candidate', enabled=True)
            (args.output / 'control.patch').write_text(base_patch, encoding='utf-8')
            (args.output / 'candidate.patch').write_text(candidate_patch, encoding='utf-8')
            arms = run_decode_aba(groups, args.output, args.port, candidate, marker=MARKER,
                                  analyze_trace=trace_summary, log_prefix=PREFIX, control_overlay=base,
                                  check_protected=protected_request)
        report['timings'] = compare_timings(arms)
        report['arms'] = arms
        report['source_unchanged'] = all(digest(p.read_bytes()) == expected for p, expected in paths.items())
        report['token_ids_match'] = not any(g['mismatches'] for arm in arms.values() for g in arm['groups'].values())
        base_logprobs = arms['A1']['protected']
        report['protected_logits_path'] = all(
            arm['protected']['trace']['scans'] == 0 and arm['protected']['tokens'] == base_logprobs['tokens']
            and arm['protected']['top_logprobs'] == base_logprobs['top_logprobs'] for arm in arms.values()
        )
        report['activation'] = (
            all(arms[name]['trace']['scans'] == 0 for name in ('A1', 'A2'))
            and arms['B']['trace']['scans'] == arms['B']['trace']['scans_in_graph'] == 8
            and ACTIVE in (args.output / 'B/server.log').read_text(encoding='utf-8', errors='replace')
        )
        gates = ('source_unchanged', 'token_ids_match', 'protected_logits_path', 'activation')
        if all(report[g] for g in gates):
            report['status'] = 'PASS'
    except Exception as error:
        report['error'] = repr(error)
        raise
    finally:
        save_json(args.output / 'report.json', report)
        archive_run(args.output)
    if report['status'] != 'PASS':
        raise RuntimeError('Service correctness or activation gates failed')


if __name__ == '__main__':
    main()
