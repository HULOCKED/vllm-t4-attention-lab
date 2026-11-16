"""Build an isolated vLLM package with a prefix-aware prefill policy."""

import difflib
import hashlib
from pathlib import Path
import textwrap

PINNED_SCHEDULER_SHA256 = '3b6dc718a7524a03e7a09e31b80bbc3ef945b8e79bebaf83054493879561f20d'
SCHEDULER_PATH = Path('v1/core/sched/scheduler.py')

POLICY = '''
def _kv_aware_prefill_cap(prefix):
    # Start from the static reference's middle-chunk cost. Round its equivalent
    # uncached chunk up to a whole page, then recover the corresponding budget.
    from math import isqrt

    budget = 896 * 897 // 2
    linear = 2 * prefix + 1
    tokens = (isqrt(linear * linear + 8 * budget) - linear) // 2
    return max(1, tokens // 16 * 16 if tokens >= 16 else tokens)
'''


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError('Pinned Scheduler patch site changed')
    return source.replace(before, after, 1)


def patch_scheduler(original):
    if hashlib.sha256(original).hexdigest() != PINNED_SCHEDULER_SHA256:
        raise RuntimeError('Unexpected Scheduler source for the KV prefill experiment')
    source = original.decode('utf-8')
    before_class = '\nclass Scheduler(SchedulerInterface):'
    source = replace_once(source, before_class, '\n' + POLICY + before_class)
    gate = '        # Local prefill cadence:'
    guard = '''        kv_prefill_with_decode = (
            self.scheduler_config.enable_chunked_prefill
            and self.scheduler_config.long_prefill_token_threshold == 512
            and long_prefill_token_threshold > 0
            and any(r.num_output_tokens > 0 and not r.is_prefill_chunk for r in self.running)
        )
        if kv_prefill_with_decode and not getattr(self, "_kv_prefill_marker_logged", False):
            print(f"KV_PREFILL_POLICY_MODULE {__file__}", flush=True)
            self._kv_prefill_marker_logged = True

'''
    source = replace_once(source, gate, guard + gate)
    old = '''if 0 < long_prefill_token_threshold < num_new_tokens:
    num_new_tokens = long_prefill_token_threshold'''
    new = '''prefill_cap = long_prefill_token_threshold
if (kv_prefill_with_decode and request.num_output_tokens == 0
        and prefix_tokens < request.num_prompt_tokens):
    prefill_cap = _kv_aware_prefill_cap(prefix_tokens)
if 0 < prefill_cap < num_new_tokens:
    num_new_tokens = prefill_cap'''
    for indentation, prefix in ((12, 'request.num_computed_tokens'), (20, 'num_computed_tokens')):
        margin = ' ' * indentation
        source = replace_once(source, '\n' + textwrap.indent(old, margin) + '\n',
                              '\n' + textwrap.indent(new.replace('prefix_tokens', prefix), margin) + '\n')
    compile(source, 'kv_prefill_scheduler.py', 'exec')
    return source


def prepare_overlay(scheduler, directory):
    original = scheduler.read_bytes()
    modified = patch_scheduler(original)
    overlay = directory / 'python_overlay' / 'vllm'
    source_root = scheduler.parents[len(SCHEDULER_PATH.parts) - 1]
    source_dir, dest_dir = source_root, overlay
    for component in SCHEDULER_PATH.parts:
        dest_dir.mkdir(parents=True)
        for entry in source_dir.iterdir():
            if entry.name not in (component, '__pycache__'):
                (dest_dir / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
        source_dir /= component
        dest_dir /= component
    dest_dir.write_text(modified, encoding='utf-8')
    patch = ''.join(difflib.unified_diff(original.decode().splitlines(keepends=True),
                                         modified.splitlines(keepends=True),
                                         fromfile='a/vllm/' + SCHEDULER_PATH.as_posix(),
                                         tofile='b/vllm/' + SCHEDULER_PATH.as_posix()))
    return overlay.parent, patch, hashlib.sha256(modified.encode()).hexdigest()
