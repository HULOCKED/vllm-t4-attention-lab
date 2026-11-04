"""Build the log-free candidate from the frozen vLLM wheel source.

This is a scoped launch-policy patch generator, not a replacement attention
kernel. Importing it never initializes CUDA or edits an installed package.
"""

import ast
import hashlib


BASELINE_SHA256 = "a1d13e015969ce0b80a1024ba9e9703bfa50481cd9aa7d8f893f6cc955e657a1"
POLICY_PATCH = '''
    # SM75 FP16 single-sequence causal prefill launch policy.
    _t4_warps2_prefill = (
        num_query_heads == 14 and num_kv_heads == 2 and head_size == 64
        and num_seqs == 1 and 128 <= max_seqlen_q <= 2001
        and block_size in (16, 32)
        and q.dtype == torch.float16 and k.dtype == torch.float16
        and v.dtype == torch.float16 and out.dtype == torch.float16
        and use_causal and not use_per_seq_causal
        and window_size == (-1, -1) and softcap == 0
        and alibi_slopes is None and qq_bias is None and sinks is None
        and mm_prefix_range is None and rswa_window is None
        and kv_quant_mode == KVQuantMode.NONE and output_scale is None
        and chunk_lookback == -1 and not use_td
        and q.device.type == "cuda"
        and torch.cuda.get_device_capability(q.device) == (7, 5)
    )
    if _t4_warps2_prefill:
        launch_num_warps = 2
'''


def guard_ast(source):
    tree = ast.parse(source)
    matches = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "_t4_warps2_prefill"
                       for target in node.targets)]
    if len(matches) != 1:
        raise ValueError("Expected one SM75 policy guard")
    return ast.dump(matches[0], include_attributes=False)


def make_clean_patch(original):
    if hashlib.sha256(original).hexdigest() != BASELINE_SHA256:
        raise ValueError("Source does not match the validated vLLM wheel snapshot")
    source = original.decode("utf-8")
    anchor = "    launch_num_stages: int | None = None"
    if source.count(anchor) != 1:
        raise ValueError("Expected exactly one launch-policy insertion anchor")
    changed = source.replace(anchor, anchor + "\n" + POLICY_PATCH, 1)
    ast.parse(changed)
    return changed.encode("utf-8")
