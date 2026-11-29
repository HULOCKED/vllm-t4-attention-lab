"""Isolated Qwen2 MLP candidate and T4 streaming A/B/A."""

import argparse
from collections import Counter
import difflib
from functools import lru_cache
import gzip
import hashlib
from importlib.metadata import distribution, version
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
import traceback


SOURCE = Path('model_executor/models/qwen2.py')
SOURCE_SHA256 = '6684104ba6dc40325bb1f6e632ec90633fa83a7b95883bb2181e9dc0008c3e21'
MARKER = 'QWEN_MMA_MODEL'
FULL_DECODE = dict(mode=0, cudagraph_mode='FULL_DECODE_ONLY', cudagraph_capture_sizes=[1])
DRIFT_CASES = (
    ('natural', 1, 18, 105053, 14777),
    ('fixed_128', 22, 13, 10668, 8720),
)


def patch_model(original, mode='fused'):
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        raise RuntimeError('Unexpected pinned Qwen2 source')
    source = original.decode('utf-8')
    forward = '''        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
'''
    candidate = '''        packed = getattr(self, "_qwen_mma_weight", None)
        if packed is not None and x.ndim == 2 and x.shape == (1, 896) and x.is_contiguous():
            from qwen_mma_serving import fused

            x = fused(x, packed)
        else:
            gate_up, _ = self.gate_up_proj(x)
            x = self.act_fn(gate_up)
'''
    if mode == 'projection':
        candidate = candidate.replace('from qwen_mma_serving import fused', 'from qwen_mma_serving import projected')
        candidate = candidate.replace('x = fused(x, packed)', 'x = self.act_fn(projected(x, packed))')
    elif mode == 'epilogue':
        candidate = candidate.replace('from qwen_mma_serving import fused', 'from qwen_mma_serving import epilogue')
        candidate = candidate.replace('x = fused(x, packed)',
                                      'gate_up, _ = self.gate_up_proj(x)\n            x = epilogue(gate_up)')
    elif mode != 'fused':
        raise ValueError(f'Unexpected Qwen MMA mode: {mode}')
    weights = '''        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
'''
    patched_weights = '''        from qwen_mma_serving import prepare_weights

        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights)
        prepare_weights(self, __file__)
        return loaded
'''
    if source.count(forward) != 1 or source.count(weights) != 1:
        raise RuntimeError('Qwen2 patch site differs')
    result = source.replace(forward, candidate).replace(weights, patched_weights)
    compile(result, SOURCE.name, 'exec')
    return result


@lru_cache(maxsize=1)
def kernels():
    from bench_qwen_gate_up_native import NativeKernels

    return NativeKernels(Path(__file__).with_name('qwen_swiglu.sm_75.cubin').read_bytes())


def prepare_weights(model, source_path):
    import torch
    from vllm.distributed import get_tensor_model_parallel_world_size

    layers = model.model.layers
    if (model.quant_config is not None or len(layers) != 24
            or get_tensor_model_parallel_world_size() != 1):
        raise RuntimeError('Qwen MMA trial expects the unquantized single-GPU Qwen2.5-0.5B model')
    for layer in layers:
        mlp = layer.mlp
        weight = mlp.gate_up_proj.weight
        if (weight.shape != (9728, 896) or weight.dtype != torch.float16
                or not weight.is_cuda or torch.cuda.get_device_capability(weight.device) != (7, 5)):
            raise RuntimeError('Qwen MMA trial expects FP16 gate/up on SM75')
        with torch.no_grad():
            packed = weight.reshape(2, 4864, 112, 8).permute(2, 0, 1, 3).contiguous()
        mlp.register_buffer('_qwen_mma_weight', packed, persistent=False)
    kernels()
    print(MARKER, Path(source_path).parents[3], flush=True)


def fused(x, packed):
    if x.dtype != packed.dtype or x.device != packed.device:
        raise RuntimeError('Qwen MMA input dtype or device differs from packed weights')
    y = x.new_empty((1, 4864))
    kernels().operation(x, packed, y, 8, 1, 'packed')()
    return y


def projected(x, packed):
    gate_up = x.new_empty((1, 9728))
    kernels().projection(x, packed, gate_up)()
    return gate_up


def epilogue(gate_up):
    y = gate_up.new_empty((1, 4864))
    kernels().epilogue(gate_up, y)()
    return y


def epilogue_bit_check(cubin):
    import torch
    import vllm._custom_ops  # Registers the installed wheel's CUDA implementations.
    from bench_qwen_gate_up_native import NativeKernels

    bits = torch.arange(-32768, 32768, device='cuda', dtype=torch.int32).short()
    native = NativeKernels(cubin)
    gates = bits.view(torch.float16)
    gates = gates[torch.isfinite(gates)]
    gate_up = gates.new_zeros((1, 9728))
    expected, got = gates.new_empty((1, 4864)), gates.new_empty((1, 4864))
    execute = native.epilogue(gate_up, got)
    by_up = {}
    for up in (1., 0.5, -0.5, 3.125, -3.125, 0.001, 64.):
        gate_up[:, 4864:].fill_(up)
        mismatches = 0
        different_finite = 0
        for batch in gates.split(4864):
            n = batch.numel()
            gate_up[0, :n].copy_(batch)
            torch.ops._C.silu_and_mul(expected, gate_up)
            execute()
            mismatches += int((expected[0, :n].view(torch.int16) != got[0, :n].view(torch.int16)).sum())
            different_finite += int((expected[0, :n] != got[0, :n]).sum())
        by_up[str(up)] = dict(bit_mismatches=mismatches, unequal_values=different_finite)
    return dict(finite_gate_encodings=gates.numel(), by_up=by_up)


def write_model_overlay(source, directory, modified, modules, *, relative=SOURCE):
    overlay = directory / 'python_overlay'
    destination = overlay / 'vllm'
    current = source.parents[len(relative.parts) - 1]
    for component in relative.parts:
        destination.mkdir(parents=True)
        for entry in current.iterdir():
            if entry.name not in (component, '__pycache__'):
                (destination / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
        destination /= component
        current /= component
    destination.write_text(modified, encoding='utf-8')
    for module, path in modules.items():
        (overlay / module).symlink_to(path, target_is_directory=path.is_dir())
    return overlay


def make_overlay(source, directory, cubin, mode='fused'):
    original = source.read_bytes()
    modified = patch_model(original, mode)
    modules = ('qwen_mma_serving.py', 'bench_qwen_gate_up_native.py', 'bench_qwen_gate_up_swiglu.py',
               'bench_lm_head_traffic.py', 'bench_lm_head_triton.py')
    overlay = write_model_overlay(source, directory, modified,
                                  {name: Path(__file__).resolve().with_name(name) for name in modules})
    (overlay / 'qwen_swiglu.sm_75.cubin').write_bytes(cubin)
    patch = difflib.unified_diff(original.decode().splitlines(keepends=True), modified.splitlines(keepends=True),
                                 fromfile='a/' + SOURCE.as_posix(), tofile='b/' + SOURCE.as_posix())
    return overlay, ''.join(patch)


def trace_summary(trace_path):
    with gzip.open(trace_path, 'rt', encoding='utf-8') as stream:
        events = json.load(stream)['traceEvents']
    names = Counter(event['name'] for event in events if event.get('cat') == 'kernel')
    fused_name = re.compile(r'\bswiglu_1_8_1_packed\b')
    fused_calls = sum(count for name, count in names.items() if fused_name.search(name))
    fused_us = sum(event['dur'] for event in events
                   if event.get('cat') == 'kernel' and fused_name.search(event.get('name', '')))
    graph_launches = sum(event.get('name') in ('cudaGraphLaunch', 'cuGraphLaunch') for event in events)
    return dict(fused_calls=fused_calls, fused_us=fused_us, graph_launches=graph_launches,
                top_kernels=names.most_common(12))


def compare_timings(arms):
    comparisons = {}
    for group in arms['A1']['groups']:
        p50 = {name: arm['groups'][group]['summary']['tpot_ms']['p50'] for name, arm in arms.items()}
        baseline = (p50['A1'] + p50['A2']) / 2
        drift = abs(p50['A2'] - p50['A1']) / baseline
        reduction = (baseline - p50['B']) / baseline
        comparisons[group] = dict(tpot_p50_ms=p50, baseline_drift_fraction=drift,
                                  relative_tpot_reduction=reduction,
                                  faster_than_both=p50['B'] < min(p50['A1'], p50['A2']))
    return comparisons


def serving_args(target, port, *, capture_sizes=None):
    from run_serving_stage1 import serving_command

    command = serving_command(target, port)
    config = FULL_DECODE if capture_sizes is None else dict(FULL_DECODE, cudagraph_capture_sizes=capture_sizes)
    command.extend(['--compilation-config', json.dumps(config),
                    '--kv-cache-memory-bytes', str(512 * 1024**2)])
    return command


def drift_replay(groups, directory, port, overlays, *, isolate=False):
    from bench_serving_stream import send_request
    from run_serving_stage1 import capture, save_json, serving

    replay = {}
    trace_checks = {}
    for arm, overlay in overlays.items():
        target = directory / arm
        target.mkdir()
        command = serving_args(target, port)
        save_json(target / 'command.json', command)
        print('QWEN_MMA_DRIFT_ARM', arm, flush=True)
        with serving(target, port, command, overlay, overlay_marker=MARKER):
            observations = {}
            for group, index, ordinal, a_id, b_id in DRIFT_CASES:
                request = dict(groups[group][index], output_length=ordinal)
                send_request(request, port, f'{arm}-{group}-warm', time.perf_counter_ns())
                rows = []
                for repeat in range(3):
                    tag = f'{arm}-{group}-{repeat}'
                    plain = send_request(request, port, f'{tag}-plain', time.perf_counter_ns())
                    scored = send_request(request, port, f'{tag}-scored', time.perf_counter_ns(), top_logprobs=5)
                    entries = scored['top_logprobs'][ordinal - 1]
                    score_a, score_b = (entries.get(f'token_id:{token}') for token in (a_id, b_id))
                    rows.append(dict(plain=plain, scored=scored, score_a=score_a, score_b=score_b))
                observations[group] = rows
            replay[arm] = observations
            save_json(target / 'replays.json', observations)
            if isolate:
                request = dict(groups['fixed_128'][0], output_length=9)
                traces = capture(port, target / 'trace', lambda: send_request(
                    request, port, f'{arm}-trace', time.perf_counter_ns()))
                rank0 = next(path for path in traces if path.name.startswith('rank0.'))
                with gzip.open(rank0, 'rt', encoding='utf-8') as stream:
                    events = json.load(stream)['traceEvents']
                names = Counter(event['name'] for event in events if event.get('cat') == 'kernel')
                routes = {'B': 'swiglu_1_8_1_packed', 'P': 'gate_up_1_8_1_packed', 'E': 'swiglu_epilogue_1'}
                counts = {route: sum(n for name, n in names.items() if symbol in name)
                          for route, symbol in routes.items()}
                graph_launches = sum(event.get('name') in ('cudaGraphLaunch', 'cuGraphLaunch') for event in events)
                trace_checks[arm] = dict(counts=counts, graph_launches=graph_launches,
                                         passed=graph_launches == 8 and all(
                                             count == (24 * graph_launches if route == arm else 0)
                                             for route, count in counts.items()))

    outcomes = {}
    for group, index, ordinal, a_id, b_id in DRIFT_CASES:
        arms = {name: replay[name][group] for name in replay}
        histories = {
            tuple(row[mode]['output_token_ids'][:ordinal - 1])
            for rows in arms.values() for row in rows for mode in ('plain', 'scored')
        }
        margins = {name: [row['score_a'] - row['score_b']
                          if None not in (row['score_a'], row['score_b']) else None for row in rows]
                   for name, rows in arms.items()}
        tokens = {name: {mode: [row[mode]['output_token_ids'][ordinal - 1] for row in rows]
                         for mode in ('plain', 'scored')} for name, rows in arms.items()}
        scoring_preserved = all(arm['plain'] == arm['scored'] for arm in tokens.values())
        reproduced = tokens['A1']['plain'] == [a_id] * 3 and tokens['B']['plain'] == [b_id] * 3
        outcomes[group] = dict(index=index, ordinal=ordinal, reference_ids=[a_id, b_id],
                               same_history=len(histories) == 1, scoring_preserved=scoring_preserved,
                               reproduced=reproduced, tokens=tokens, score_a_minus_b=margins)
    return (outcomes, trace_checks) if isolate else outcomes


def decode_workload(workload, smoke):
    from bench_serving_stream import make_requests
    natural = [row['prompt'] for row in json.loads(workload.read_text()) if row['group'] == 'general']
    count = 2 if smoke else 24
    return dict(natural=[dict(index=i, prompt=natural[i % len(natural)], output_length=64)
                         for i in range(count)], fixed_128=make_requests('decode_c1', count, 20261119))


def run_decode_aba(groups, directory, port, overlay, *, marker, analyze_trace, log_prefix='QWEN_MMA',
                   control_overlay=None, check_protected=None):
    from bench_serving_stream import send_request, summary
    from run_serving_stage1 import capture, save_json, serving

    arms = {}
    reference = {}
    for arm in ('A1', 'B', 'A2'):
        target = directory / arm
        target.mkdir()
        command = serving_args(target, port)
        save_json(target / 'command.json', command)
        print(f'{log_prefix}_ARM', arm, flush=True)
        with serving(target, port, command, overlay if arm == 'B' else control_overlay, overlay_marker=marker):
            for name, requests in groups.items():
                for request in requests[:2]:
                    send_request(request, port, f'{arm}-{name}-warm', time.perf_counter_ns())
            outcome = {}
            for name, requests in groups.items():
                start = time.perf_counter_ns()
                rows = [send_request(request, port, f'{arm}-{name}', start) for request in requests]
                elapsed = (time.perf_counter_ns() - start) / 1e6
                tokens = [row['output_token_ids'] for row in rows]
                expected = reference.setdefault(name, tokens)
                mismatches = [dict(request=i, first_token=next(j for j, pair in enumerate(zip(want, got))
                                                               if pair[0] != pair[1]) + 1)
                              for i, (want, got) in enumerate(zip(expected, tokens, strict=True)) if want != got]
                outcome[name] = dict(summary=summary(rows, elapsed), mismatches=mismatches)
                save_json(target / f'{name}.json', dict(**outcome[name], requests=rows))
                print(f'{log_prefix}_RESULT', arm, name, json.dumps(outcome[name]), flush=True)

            request = dict(groups['fixed_128'][0], output_length=9)
            paths = capture(port, target / 'trace', lambda: send_request(request, port, f'{arm}-trace',
                                                                        time.perf_counter_ns()))
            rank0 = next(path for path in paths if path.name.startswith('rank0.'))
            observed = analyze_trace(rank0)
            save_json(target / 'trace-summary.json', observed)
            print(f'{log_prefix}_TRACE', arm, json.dumps(observed), flush=True)
            arms[arm] = dict(groups=outcome, trace=observed)
            if check_protected is not None:
                arms[arm]['protected'] = check_protected(
                    request, port, target, arm, rank0.parent)
    return arms


def experiment(directory, cwd, source, pack, workload, port, smoke, diagnose_drift, isolate=False):
    from run_serving_stage1 import save_json

    groups = decode_workload(workload, smoke)
    save_json(directory / 'workload.json', groups)
    with TemporaryDirectory(prefix='qwen_mma_', dir=cwd) as tmp:
        overlay, patch = make_overlay(source, Path(tmp), pack)
        (directory / 'qwen2.patch').write_text(patch, encoding='utf-8')
        if isolate:
            overlays = {'A1': None}
            for arm, mode in (('P', 'projection'), ('E', 'epilogue')):
                overlays[arm], variant = make_overlay(source, Path(tmp) / arm, pack, mode)
                (directory / f'qwen2.{arm}.patch').write_text(variant, encoding='utf-8')
            overlays['B'] = overlay
            return drift_replay(groups, directory, port, overlays, isolate=True)
        if diagnose_drift:
            return drift_replay(groups, directory, port, {'A1': None, 'B': overlay})
        return run_decode_aba(groups, directory, port, overlay, marker=MARKER, analyze_trace=trace_summary)


def main():
    from bench_qwen_gate_up_native import compile_cuda
    from run_serving_stage1 import BASE_SOURCE_SHA256, COMMIT, archive_run, digest, save_json
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel', type=Path, required=True)
    parser.add_argument('--workload', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8054)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--diagnose-drift', action='store_true')
    mode.add_argument('--isolate-drift', action='store_true')
    parser.add_argument('--precise-silu', action='store_true')
    parser.add_argument('--mma-chains', type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument('--check-epilogue', action='store_true')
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
        attention = installed.locate_file('vllm/v1/attention/ops/triton_unified_attention.py')
        if digest(attention.read_bytes()) != BASE_SOURCE_SHA256:
            raise RuntimeError('Expected unmodified pinned Attention source')
        source = installed.locate_file('vllm/' + SOURCE.as_posix())
        patch_model(source.read_bytes())
        cubin, ptx = compile_cuda(args.kernel, 'sm_75', precise_silu=args.precise_silu,
                                 mma_chains=args.mma_chains)
        report['precise_silu'] = args.precise_silu
        report['mma_chains'] = args.mma_chains
        if args.check_epilogue:
            report['epilogue_bit_check'] = epilogue_bit_check(cubin)
            print('QWEN_MMA_EPILOGUE_BITS', json.dumps(report['epilogue_bit_check']), flush=True)
        report['cubin_sha256'] = digest(cubin)
        (args.output / 'qwen_swiglu.sm_75.ptx').write_bytes(ptx)
        results = experiment(args.output, args.output.parent, source, cubin, args.workload,
                             args.port, args.smoke, args.diagnose_drift, args.isolate_drift)
        if args.isolate_drift:
            cases, traces = results
            unchanged = digest(source.read_bytes()) == SOURCE_SHA256
            routes_ok = all(trace['passed'] for trace in traces.values())
            comparable = all(case['same_history'] and case['scoring_preserved']
                             and case['tokens']['A1']['plain'] == [case['reference_ids'][0]] * 3
                             and all(len(set(arm['plain'])) == 1 for arm in case['tokens'].values())
                             and all(None not in margins for margins in case['score_a_minus_b'].values())
                             for case in cases.values())
            status = ('PASS' if comparable else 'INCONCLUSIVE') if unchanged and routes_ok else 'FAIL'
            report.update(drift_replay=cases, route_checks=traces, source_unchanged=unchanged, status=status)
            print('QWEN_MMA_ISOLATION_REPORT', json.dumps(report), flush=True)
            return
        if args.diagnose_drift:
            unchanged = digest(source.read_bytes()) == SOURCE_SHA256
            comparable = all(case['same_history'] and case['scoring_preserved'] and case['reproduced']
                             and all(None not in margins for margins in case['score_a_minus_b'].values())
                             for case in results.values())
            status = ('PASS' if comparable else 'INCONCLUSIVE') if unchanged else 'FAIL'
            report.update(drift_replay=results, source_unchanged=unchanged, status=status)
            print('QWEN_MMA_DRIFT_REPORT', json.dumps(report), flush=True)
            return
        arms = results
        trace_ok = all(trial['trace']['graph_launches'] > 0 and trial['trace']['fused_calls'] == (24 * 8 if arm == 'B' else 0)
                       for arm, trial in arms.items())
        outputs_ok = all(not trial['mismatches'] for arm in arms.values() for trial in arm['groups'].values())
        source_ok = digest(source.read_bytes()) == SOURCE_SHA256
        report.update(arms=arms, timing=compare_timings(arms), trace_ok=trace_ok,
                      outputs_identical=outputs_ok, source_unchanged=source_ok,
                      status='PASS' if trace_ok and outputs_ok and source_ok else 'FAIL')
        print('QWEN_MMA_REPORT', json.dumps(report), flush=True)
    except BaseException:
        report['error'] = traceback.format_exc()
        raise
    finally:
        save_json(args.output / 'report.json', report)
        archive_run(args.output)


if __name__ == '__main__':
    main()
