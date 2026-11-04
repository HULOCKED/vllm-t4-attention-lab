"""CPU checks, exact clean-candidate diff and deterministic Colab bundle."""

import ast
from collections import Counter
import difflib
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import zipfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from kernels import attention_sm75_policy as policy


def sha(data):
    return hashlib.sha256(data).hexdigest()


def selected_functions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != set(names):
        raise AssertionError("Missing CPU-test function")
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)


def main():
    archive = REPO / "results/artifacts/attention_20261030/evidence.zip"
    with zipfile.ZipFile(archive) as z:
        root = next(name.rsplit("/", 1)[0] for name in z.namelist()
                    if name.startswith("attention_e2e_aba_") and name.endswith("/attention_original.py"))
        original = z.read(root + "/attention_original.py")
        previous = z.read(root + "/attention_guarded_warps2.py")
        trace_name = next(name for name in z.namelist() if name.startswith("triton_attention_ab_")
                          and name.endswith(".pt.trace.json.gz"))
        trace = json.loads(gzip.decompress(z.read(trace_name)))
    clean = policy.make_clean_patch(original)
    if policy.guard_ast(clean.decode()) != policy.guard_ast(previous.decode()):
        raise AssertionError("Guard semantics changed")
    if "logger.info" in policy.POLICY_PATCH or "globals()" in policy.POLICY_PATCH:
        raise AssertionError("Experimental instrumentation remains")
    namespace = dict(ast=ast, SimpleNamespace=SimpleNamespace, PATCH=policy.POLICY_PATCH)
    selected_functions(REPO / "benchmarks/bench_attention_e2e.py", {"guard_self_test"}, namespace)
    guard_checks = namespace["guard_self_test"]()

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(text.encode("utf-8"))

    tests = dict(random=random, math=math, STYLES=("english", "chinese", "code"),
                 REVISION="7ae557604adf67be50417f59c2c2f167def9a775",
                 base=SimpleNamespace(MODEL="Qwen/Qwen2.5-0.5B-Instruct", LENGTHS=(128, 512, 964, 2001)))
    selected_functions(REPO / "benchmarks/bench_attention_e2e_clean.py",
                       {"workload", "inspect_attention_trace"}, tests)
    data = tests["workload"](Tokenizer(), 4)
    counts = Counter(data["measured_order"])
    if len(data["cases"]) != 12 or len(data["measured_order"]) != 48 or set(counts.values()) != {4}:
        raise AssertionError("Invalid diverse workload matrix")
    if any(len(case["token_ids"]) != case["prompt_tokens"] for case in data["cases"].values()):
        raise AssertionError("Invalid exact token count")
    if data != tests["workload"](Tokenizer(), 4):
        raise AssertionError("Workload construction is nondeterministic")
    resources = tests["inspect_attention_trace"](trace, 128, 96)
    try:
        tests["inspect_attention_trace"](trace, 64, 96)
    except RuntimeError:
        pass
    else:
        raise AssertionError("GPU launch proof accepted the wrong thread count")
    target = "vllm/v1/attention/ops/triton_unified_attention.py"
    diff = "diff --git a/" + target + " b/" + target + "\n" + "".join(difflib.unified_diff(
        original.decode().splitlines(keepends=True), clean.decode().splitlines(keepends=True),
        fromfile="a/" + target, tofile="b/" + target))
    patch = REPO / "patches/vllm_0.32.0_sm75_attention_warps2_clean.patch"
    patch.parent.mkdir(parents=True, exist_ok=True)
    patch.write_text(diff, encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="attention_clean_check_") as temp:
        path = Path(temp) / target
        path.parent.mkdir(parents=True)
        path.write_bytes(original)
        for arguments in (("--check",), (), ("--reverse", "--check"), ("--reverse",)):
            subprocess.run(["git", "apply", *arguments, str(patch)], cwd=temp,
                           check=True, capture_output=True, text=True)
            if not arguments and path.read_bytes() != clean:
                raise AssertionError("Patch does not reproduce clean source")
        if path.read_bytes() != original:
            raise AssertionError("Patch did not reverse exactly")
    names = ["benchmarks/bench_attention_e2e_clean.py", "benchmarks/bench_attention_e2e.py",
             "benchmarks/bench_attention_warps.py", "benchmarks/probe_attention_policy.py",
             "kernels/attention_sm75_policy.py", "kernels/__init__.py"]
    contents = {name: (REPO / name).read_bytes() for name in names}
    for name, content in contents.items():
        ast.parse(content.decode("utf-8"), filename=name)
    manifest = dict(entrypoint="benchmarks/bench_attention_e2e_clean.py", model_revision=tests["REVISION"],
                    original_source_sha256=sha(original), clean_source_sha256=sha(clean),
                    files={name: sha(value) for name, value in contents.items()})
    contents["bundle_manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True).encode()
    bundle = REPO / "cloud/attention_clean_repeat_bundle.zip"
    with zipfile.ZipFile(bundle, "w") as z:
        for name in sorted(contents):
            info = zipfile.ZipInfo(name, date_time=(2026, 10, 30, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, contents[name])
    with zipfile.ZipFile(bundle) as z:
        for name, content in contents.items():
            if z.read(name) != content:
                raise AssertionError("Bundle round-trip mismatch")
    result = dict(status="PASS_CPU_ONLY", guard_ast_unchanged=True, guard_checks=guard_checks,
                  syntax_checks=len(names), workload_cases=12, measured_requests_per_phase=48,
                  trace_parser_validated_on_archived_gpu_calls=len(resources),
                  wrong_gpu_thread_count_rejected=True, patch_apply_and_reverse=True,
                  original_sha256=sha(original), clean_sha256=sha(clean),
                  patch_sha256=sha(patch.read_bytes()), bundle_sha256=sha(bundle.read_bytes()),
                  gpu_validation="pending; previous performance does not validate this exact cleaned source")
    output = REPO / "results/artifacts/attention_clean_candidate"
    output.mkdir(parents=True, exist_ok=True)
    (output / "cpu_checks.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("bundle:", bundle)


if __name__ == "__main__":
    main()
