"""Patch the pinned GPU sampler for an all-greedy, unfiltered batch."""

import difflib
import hashlib
from pathlib import Path

SAMPLER_SHA256 = 'e075d808fedef4bad38b8cff574b74eb48a19d7e7f392b481f16692e98574b66'
ARGMAX_SHA256 = '6c2897be330b1de9a22257b192120d23bd69f84c085acee4ea346e4f98b778a5'
SAMPLER_PATH = Path('v1/worker/gpu/sample/sampler.py')


def patch_sampler(original):
    if hashlib.sha256(original).hexdigest() != SAMPLER_SHA256:
        raise RuntimeError('Unexpected pinned GPU Sampler source')
    source = original.decode()
    anchor = '        top_k, top_p, has_topp_only_rows = self.sampling_states.get_top_k_top_p(\n'
    if source.count(anchor) != 1:
        raise RuntimeError('Greedy sampler patch site differs')
    replacement = '''        if (
            processed_logits.is_cuda
            and processed_logits.dtype in (torch.float16, torch.float32, torch.bfloat16)
            and processed_logits.stride(-1) == 1
            and processed_logits.shape[-1] >= 4096
            and np.all(self.sampling_states.temperature.np[idx_mapping_np] == 0.0)
            and np.all(self.sampling_states.top_k.np[idx_mapping_np] == self.sampling_states.vocab_size)
            and np.all(self.sampling_states.top_p.np[idx_mapping_np] == 1.0)
        ):
            from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

            if not getattr(self, "_greedy_fastpath_logged", False):
                print(f"GREEDY_SAMPLER_FASTPATH {__file__}", flush=True)
                self._greedy_fastpath_logged = True
            return greedy_argmax(processed_logits), processed_logits
'''
    source = source.replace(anchor, replacement + anchor, 1)
    compile(source, 'greedy_sampler.py', 'exec')
    return source


def patch_argmax(original):
    if hashlib.sha256(original).hexdigest() != ARGMAX_SHA256:
        raise RuntimeError('Unexpected pinned greedy argmax source')
    before = 'logits.dtype not in (torch.bfloat16, torch.float32)'
    source = original.decode()
    if source.count(before) != 1:
        raise RuntimeError('Greedy argmax dtype guard differs')
    return source.replace(before, 'logits.dtype not in (torch.float16, torch.bfloat16, torch.float32)')


def prepare_sampler_overlay(sampler, directory):
    original = sampler.read_bytes()
    modified = patch_sampler(original)
    overlay = directory / 'python_overlay' / 'vllm'
    source_dir = sampler.parents[len(SAMPLER_PATH.parts) - 1]
    dest_dir = overlay
    for component in SAMPLER_PATH.parts:
        dest_dir.mkdir(parents=True)
        for entry in source_dir.iterdir():
            skip = {component, '__pycache__'}
            if dest_dir == overlay.joinpath(*SAMPLER_PATH.parts[:-1]):
                skip.add('greedy_argmax.py')
            if entry.name not in skip:
                (dest_dir / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
        source_dir /= component
        dest_dir /= component
    dest_dir.write_text(modified)
    original_argmax = sampler.with_name('greedy_argmax.py').read_bytes()
    modified_argmax = patch_argmax(original_argmax)
    dest_dir.with_name('greedy_argmax.py').write_text(modified_argmax)
    patch = ''.join(difflib.unified_diff(original.decode().splitlines(keepends=True),
                                        modified.splitlines(keepends=True), fromfile='a/' + SAMPLER_PATH.as_posix(),
                                        tofile='b/' + SAMPLER_PATH.as_posix()))
    patch += ''.join(difflib.unified_diff(original_argmax.decode().splitlines(keepends=True),
                                        modified_argmax.splitlines(keepends=True), fromfile='a/greedy_argmax.py',
                                        tofile='b/greedy_argmax.py'))
    return overlay.parent, patch, hashlib.sha256(modified.encode()).hexdigest()


def validate_greedy_kernel(candidate_path):
    import torch
    import triton.testing
    import importlib.util

    spec = importlib.util.spec_from_file_location('greedy_candidate', candidate_path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    greedy_argmax = module.greedy_argmax
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    cases = []
    for dtype in (torch.float16, torch.float32, torch.bfloat16):
        for rows, vocab in ((1, 4096), (3, 4097), (1, 151936), (8, 151936)):
            for edge in ('random', 'ties', 'masked', 'nan', 'all_masked'):
                logits = torch.randn(rows, vocab, device='cuda', dtype=dtype)
                if edge == 'ties':
                    logits[:, [3, vocab - 2]] = 100
                elif edge == 'masked':
                    logits[:, :2048] = float('-inf')
                elif edge == 'nan':
                    logits[:, [1, 2049]] = float('nan')
                elif edge == 'all_masked':
                    logits.fill_(float('-inf'))
                mapping = torch.arange(rows, device='cuda', dtype=torch.int32)
                temps = torch.zeros(rows, device='cuda')
                seeds = torch.arange(rows, device='cuda', dtype=torch.int64)
                pos = torch.zeros(rows, device='cuda', dtype=torch.int64)

                def baseline():
                    return gumbel_sample(logits, mapping, temps, seeds, pos, False, False)

                expected = baseline()
                actual = greedy_argmax(logits)
                if not torch.equal(actual, expected):
                    raise RuntimeError(f'Greedy kernel mismatch: {dtype}, {rows}, {vocab}, {edge}')
                case = dict(dtype=str(dtype), rows=rows, vocab=vocab, edge=edge)
                if edge == 'random' and rows == 1 and vocab == 151936:
                    case.update(baseline_us=1000 * triton.testing.do_bench(baseline),
                                candidate_us=1000 * triton.testing.do_bench(lambda: greedy_argmax(logits)))
                cases.append(case)
    return cases
