"""Prepare an isolated async n-gram Scheduler with committed-history admission."""

import difflib
import hashlib
from pathlib import Path


SOURCE_PATH = Path('v1/core/sched/async_scheduler.py')
SOURCE_SHA256 = 'e67b0005e481f614d4cc3859c0f1e345761941c61dfac7bd75223c6b5141acce'


def has_recent_pair_match(request):
    """Track repeated pairs in append-only committed token history."""
    history = request.all_token_ids
    state = getattr(request, '_lookup_pair_gate_state', None)
    size = len(history)
    if state is None or state[0] > size:
        state = (1, set(), -4)
    previous_size, pairs, last_match = state
    for index in range(previous_size, size):
        pair = (history[index - 1], history[index])
        if pair in pairs:
            last_match = index
        else:
            pairs.add(pair)
    request._lookup_pair_gate_state = (max(size, 1), pairs, last_match)
    return last_match >= max(1, size - 4)


def should_admit_lookup(request):
    params = request.sampling_params
    if (
        params is None
        or params.temperature != 0
        or request.use_structured_output
        or request.resumable
        or request.prompt_token_ids is None
        or request.has_encoder_inputs
    ):
        return True
    return has_recent_pair_match(request)


def patch_async_scheduler(original):
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        raise RuntimeError('Unexpected pinned async Scheduler source')
    import inspect

    source = original.decode()
    before_class = 'class AsyncScheduler(Scheduler):\n'
    helpers = '\n\n'.join(inspect.getsource(fn).rstrip() for fn in (has_recent_pair_match, should_admit_lookup))
    source = source.replace(before_class, helpers + '\n\n\n' + before_class, 1)
    init = '        self.pp_size = self.parallel_config.pipeline_parallel_size\n'
    settings = '''        spec = self.vllm_config.speculative_config
        self._lookup_gate_enabled = (
            self.use_v2_model_runner
            and spec is not None
            and spec.method == "ngram"
            and spec.prompt_lookup_min == 2
            and self.num_spec_tokens == 2
            and self.pp_size == 1
            and self.parallel_config.tensor_parallel_size == 1
            and self.parallel_config.data_parallel_size == 1
        )
        if self._lookup_gate_enabled:
            from pathlib import Path

            logger.info("LOOKUP_GATE_MODULE %s", Path(__file__).parents[4])
'''
    slot = '            request.spec_token_ids = self._spec_token_placeholders\n'
    admission = '''            if self._lookup_gate_enabled and not should_admit_lookup(request):
                request.spec_token_ids = []
            else:
                request.spec_token_ids = self._spec_token_placeholders
'''
    if source.count(init) != 1 or source.count(slot) != 1:
        raise RuntimeError('Async Scheduler patch site differs')
    source = source.replace(init, init + settings, 1).replace(slot, admission, 1)
    compile(source, SOURCE_PATH.name, 'exec')
    return source


def prepare_lookup_overlay(path, directory):
    original = path.read_bytes()
    source = patch_async_scheduler(original)
    overlay = directory / 'python_overlay' / 'vllm'
    source_dir = path.parents[len(SOURCE_PATH.parts) - 1]
    dest = overlay
    for component in SOURCE_PATH.parts:
        dest.mkdir(parents=True)
        for entry in source_dir.iterdir():
            if entry.name not in (component, '__pycache__'):
                (dest / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
        source_dir /= component
        dest /= component
    dest.write_text(source, encoding='utf-8')
    patch = ''.join(difflib.unified_diff(original.decode().splitlines(keepends=True), source.splitlines(keepends=True),
                                        fromfile='a/' + SOURCE_PATH.as_posix(), tofile='b/' + SOURCE_PATH.as_posix()))
    return overlay.parent, patch, hashlib.sha256(source.encode()).hexdigest()
