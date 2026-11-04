"""Inspect real SM75 Attention PTX and a compile-only SM80 control.

No installed source is changed. The SM80 kernel is never launched on T4.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distribution, version
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import traceback
import zipfile

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import bench_attention_warps as fixtures


@triton.jit
def dot_probe(a, b, out):
    m = tl.arange(0, 16)
    n = tl.arange(0, 16)
    k = tl.arange(0, 32)
    av = tl.load(a + m[:, None] * 32 + k[None, :])
    bv = tl.load(b + k[:, None] * 16 + n[None, :])
    cv = tl.dot(av, bv)
    tl.store(out + m[:, None] * 16 + n[None, :], cv)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def inspect(kernel, name, work):
    for kind in ("ptx", "ttgir"):
        (work / (name + "." + kind)).write_text(kernel.asm[kind], encoding="utf-8")
    # Count actual PTX instructions, excluding comments and identifiers.
    ptx = re.sub(r"//[^\n]*", "", kernel.asm["ptx"])
    return dict(mma_sync=len(re.findall(r"\bmma\.sync\.", ptx)),
                wmma_mma=len(re.findall(r"\bwmma\.mma\.", ptx)),
                fma_f32=len(re.findall(r"\bfma\.[^\s;]*f32\b", ptx)),
                ptx_sha256=sha(kernel.asm["ptx"].encode()),
                num_warps=kernel.metadata.num_warps,
                registers=getattr(kernel, "n_regs", None), shared_bytes=kernel.metadata.shared)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.unified_attention


def observe(fn, kwargs):
    namespace = fn.__globals__
    actual = namespace["kernel_unified_attention"]
    observed = []

    class Observer:
        def __getitem__(self, grid):
            def launch(*args, **meta):
                kernel = actual[grid](*args, **meta)
                observed.append(kernel)
                return kernel
            return launch

    namespace["kernel_unified_attention"] = Observer()
    try:
        fn(**kwargs)
        torch.cuda.synchronize()
    finally:
        namespace["kernel_unified_attention"] = actual
    assert len(observed) == 1
    return observed[0]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    assert args.output_root.is_dir()
    assert torch.cuda.get_device_capability() == (7, 5)
    assert version("vllm") == "0.33.0rc1.dev477+gbe09292f0"
    assert version("triton") == "3.8.0"
    source = Path(distribution("vllm").locate_file("vllm/v1/attention/ops/triton_unified_attention.py"))
    original = source.read_bytes()
    assert sha(original) == "c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da"
    parent = Path(__file__).resolve().parent
    candidate = (parent / "upstream_attention_warps2.py").read_bytes()
    assert sha(candidate) == "328d266e634f5ab86a9f38ade365b6b6f8e8f43287b9fe0563405dbe9426e2ce"
    stamp = datetime.now(timezone.utc).strftime("attention_codegen_%Y%m%d_%H%M%S_%f_utc")
    work = Path(tempfile.mkdtemp(prefix="attention_codegen_"))
    report = dict(status="RUNNING", gpu=torch.cuda.get_device_name(),
                  packages={n: version(n) for n in ("vllm", "torch", "triton")},
                  original_sha256=sha(original), candidate_sha256=sha(candidate),
                  sm80_execution=False, kernels={})
    shutil.copy2(__file__, work / Path(__file__).name)
    shutil.copy2(fixtures.__file__, work / "bench_attention_warps.py")
    (work / "attention_original.py").write_bytes(original)
    (work / "attention_candidate.py").write_bytes(candidate)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        kwargs, reference = fixtures.fixture([(964, 0)], 20261103)
        for name, data, warps in (("attention_baseline", original, 4), ("attention_warps2", candidate, 2)):
            path = work / (name + ".py")
            path.write_bytes(data)
            fn = load(path, name + work.name)
            kwargs["out"].fill_(float("nan"))
            compiled = observe(fn, kwargs)
            absolute, scaled = fixtures.errors(kwargs, reference)
            row = inspect(compiled, name, work)
            assert row["num_warps"] == warps
            row.update(max_abs_error=absolute, scaled_error=scaled)
            report["kernels"][name] = row
            print(name, json.dumps(row), flush=True)
        a = torch.randn((16, 32), device="cuda", dtype=torch.float16)
        b = torch.randn((32, 16), device="cuda", dtype=torch.float16)
        out = torch.empty((16, 16), device="cuda", dtype=torch.float32)
        compiled = dot_probe[(1,)](a, b, out, num_warps=4)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, a.float() @ b.float(), atol=1e-4, rtol=1e-4)
        report["kernels"]["dot_sm75_executed"] = inspect(compiled, "dot_sm75", work)
        ast_source = ASTSource(dot_probe, signature={"a": "*fp16", "b": "*fp16", "out": "*fp32"})
        control = triton.compile(ast_source, target=GPUTarget("cuda", 80, 32), options={"num_warps": 4})
        report["kernels"]["dot_sm80_compile_only"] = inspect(control, "dot_sm80_compile_only", work)
        for name in ("attention_baseline", "attention_warps2", "dot_sm75_executed"):
            row = report["kernels"][name]
            assert row["mma_sync"] == row["wmma_mma"] == 0 and row["fma_f32"] > 0, name
        assert report["kernels"]["dot_sm80_compile_only"]["mma_sync"] > 0
        report["status"] = "PASS"
        print("SM75_FMA_AND_SM80_MMA_CONTROL_CONFIRMED", flush=True)
    except BaseException:
        report.update(status="FAIL", error=traceback.format_exc())
        raise
    finally:
        report["installed_source_unchanged"] = source.read_bytes() == original
        (work / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        manifest = {p.name: sha(p.read_bytes()) for p in work.iterdir() if p.is_file()}
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        destination = args.output_root / stamp
        shutil.copytree(work, destination, ignore=shutil.ignore_patterns("__pycache__"))
        exports = args.output_root / "exports"
        exports.mkdir(exist_ok=True)
        exported = exports / (stamp + ".zip")
        members = {stamp + "/" + name: h for name, h in manifest.items()}
        members[stamp + "/manifest.json"] = sha((work / "manifest.json").read_bytes())
        with zipfile.ZipFile(exported, "w", zipfile.ZIP_DEFLATED) as z:
            for name in members:
                z.write(work / Path(name).name, name)
            z.writestr("archive_manifest.json", json.dumps(dict(files=members), indent=2))
        with zipfile.ZipFile(exported) as z:
            assert all(sha(z.read(n)) == h for n, h in members.items())
        print("status:", report["status"], flush=True)
        print("export_zip:", exported, flush=True)
        print("export_zip_sha256:", sha(exported.read_bytes()), flush=True)


if __name__ == "__main__":
    main()
