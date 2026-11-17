"""Build an isolated vLLM package with a prefix-aware prefill policy."""

import difflib
import hashlib
from pathlib import Path
import textwrap

PINNED_SCHEDULER_SHA256 = '3b6dc718a7524a03e7a09e31b80bbc3ef945b8e79bebaf83054493879561f20d'
SCHEDULER_PATH = Path('v1/core/sched/scheduler.py')
SHARED_WORK_BUDGET = 800_000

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

SHARED_POLICY = f'''
class _PrefillStepBudget:
    # Charge causal pairs plus a linear term for token-proportional work.
    def __init__(self, eligible_prefills):
        self.remaining = {SHARED_WORK_BUDGET}
        self.eligible_prefills = eligible_prefills
        self.charges = {{}}

    def cap(self, prefix):
        from math import isqrt

        share = self.remaining // max(1, self.eligible_prefills - len(self.charges))
        linear = 2 * (prefix + 128) + 1
        tokens = (isqrt(linear * linear + 8 * share) - linear) // 2
        return tokens // 16 * 16 if tokens >= 16 else tokens

    def charge(self, request_id, prefix, tokens):
        work = tokens * (prefix + 128) + tokens * (tokens + 1) // 2
        assert request_id not in self.charges and 0 <= work <= self.remaining
        self.charges[request_id] = work
        self.remaining -= work

    def refund(self, request_id):
        self.remaining += self.charges.pop(request_id, 0)
'''


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise RuntimeError('Pinned Scheduler patch site changed')
    return source.replace(before, after, 1)


def patch_scheduler(original, shared_budget=False):
    if hashlib.sha256(original).hexdigest() != PINNED_SCHEDULER_SHA256:
        raise RuntimeError('Unexpected Scheduler source for the KV prefill experiment')
    source = original.decode('utf-8')
    before_class = '\nclass Scheduler(SchedulerInterface):'
    implementation = POLICY + (SHARED_POLICY if shared_budget else '')
    source = replace_once(source, before_class, '\n' + implementation + before_class)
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
    if shared_budget:
        guard += '''        prefill_step_budget = None
        if kv_prefill_with_decode:
            active_decodes = sum(r.num_output_tokens > 0 and not r.is_prefill_chunk
                                 for r in self.running)
            eligible_prefills = num_eligible_reqs - active_decodes
            if eligible_prefills > 1:
                prefill_step_budget = _PrefillStepBudget(eligible_prefills)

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
    if shared_budget:
        new += '''
if (prefill_step_budget is not None and request.num_output_tokens == 0
        and prefix_tokens < request.num_prompt_tokens):
    num_new_tokens = min(num_new_tokens, prefill_step_budget.cap(prefix_tokens))'''
    for indentation, commit_indent, prefix in ((12, 12, 'request.num_computed_tokens'),
                                                (20, 16, 'num_computed_tokens')):
        margin = ' ' * indentation
        source = replace_once(source, '\n' + textwrap.indent(old, margin) + '\n',
                              '\n' + textwrap.indent(new.replace('prefix_tokens', prefix), margin) + '\n')
        if shared_budget:
            margin = ' ' * commit_indent
            commit = 'num_scheduled_tokens[request_id] = num_new_tokens'
            charge = '''if (prefill_step_budget is not None and request.num_output_tokens == 0
        and prefix_tokens < request.num_prompt_tokens and num_new_tokens > 0):
    prefill_step_budget.charge(request_id, prefix_tokens, num_new_tokens)'''
            source = replace_once(source, '\n' + margin + commit + '\n',
                                  '\n' + textwrap.indent(charge.replace('prefix_tokens', prefix), margin)
                                  + '\n' + margin + commit + '\n')
    if shared_budget:
        refund = '                            token_budget += restored\n'
        source = replace_once(source, refund, refund +
                              '                            if prefill_step_budget is not None:\n'
                              '                                prefill_step_budget.refund(preempted_req_id)\n')
    compile(source, 'kv_prefill_scheduler.py', 'exec')
    return source


def trace_drift_step(source, prompt_signature, output_ordinal):
    anchor = '            new_token_ids = generated_token_ids\n'
    probe = f'''            if (new_token_ids and request.num_output_tokens == {output_ordinal - 1}
                    and request.prompt_token_ids is not None
                    and list(request.prompt_token_ids[:{len(prompt_signature)}]) == {prompt_signature!r}):
                from json import dumps

                print("FIXED_RATE_DRIFT_STEP " + dumps(dict(
                    request_id=req_id, token_id=int(new_token_ids[0]), row_index=req_index,
                    num_scheduled_tokens=scheduler_output.num_scheduled_tokens,
                    total_num_scheduled_tokens=scheduler_output.total_num_scheduled_tokens)), flush=True)
'''
    return replace_once(source, anchor, anchor + probe)


def prepare_overlay(scheduler, directory, shared_budget=False, *, trace_target=None):
    original = scheduler.read_bytes()
    modified = patch_scheduler(original, shared_budget)
    if trace_target is not None:
        modified = trace_drift_step(modified, *trace_target)
        compile(modified, 'kv_prefill_scheduler.py', 'exec')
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
