"""Kernel regression/performance on the exact official pinned-commit wheel.

No installed source is modified. Serving is validated by the separate A/B/A.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
from importlib.metadata import version, distribution
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile

import torch
import bench_attention_boundaries as study
import bench_attention_warps as base
from probe_attention_policy import launch_metadata

COMMIT = "be09292f0904ae594c5eeca401a926baefb90be5"
UPSTREAM_SHA = "c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da"
CANDIDATE_SHA = "328d266e634f5ab86a9f38ade365b6b6f8e8f43287b9fe0563405dbe9426e2ce"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.unified_attention


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if not args.output_root.is_dir() or torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("Need backup directory and SM75")
    packages = {n: version(n) for n in ("vllm", "torch", "triton")}
    if packages != dict(vllm="0.33.0rc1.dev477+gbe09292f0", torch="2.14.0+cu130", triton="3.8.0"):
        raise RuntimeError("Pinned packages required")
    parent = Path(__file__).resolve().parent
    upstream = (parent / "upstream_attention.py").read_bytes()
    candidate = (parent / "upstream_attention_warps2.py").read_bytes()
    if sha(upstream) != UPSTREAM_SHA or sha(candidate) != CANDIDATE_SHA:
        raise RuntimeError("Upstream snapshot/candidate mismatch")
    installed_path = Path(base.original.__file__)
    installed = installed_path.read_bytes()
    if installed != upstream:
        raise RuntimeError("Installed source no longer matches wheel baseline")
    stamp = datetime.now(timezone.utc).strftime("attention_upstream_kernel_%Y%m%d_%H%M%S_%f_utc")
    work = Path(tempfile.mkdtemp(prefix="attention_upstream_kernel_"))
    destination = args.output_root / stamp
    destination.mkdir()
    for name in (Path(__file__).name, "upstream_attention.py", "upstream_attention_warps2.py",
                 "bench_attention_boundaries.py", "bench_attention_warps.py", "probe_attention_policy.py"):
        shutil.copy2(parent / name, work / name)
    shutil.copy2(Path(study.policy.__file__), work / "attention_sm75_policy.py")
    (work / "installed_attention.py").write_bytes(installed)
    report = dict(status="RUNNING", schema="upstream_attention_kernel_v1", upstream_commit=COMMIT,
        upstream_source_sha256=UPSTREAM_SHA, candidate_sha256=CANDIDATE_SHA,
        installed_source_sha256=sha(installed), packages=packages, gpu=torch.cuda.get_device_name(),
        scope="exact official commit wheel and dependencies; isolated kernel study",
        metric="CUDA Graph GPU microseconds per isolated attention call", atol=base.ATOL,
        rtol=base.RTOL, rounds=7, calls_per_graph=8, replays_per_sample=2, jobs=[])
    try:
        provenance = json.loads(distribution("vllm").read_text("direct_url.json"))
        if f"https://wheels.vllm.ai/{COMMIT}/" not in provenance["url"]:
            raise RuntimeError("Unexpected official wheel provenance")
        report["wheel_provenance"] = provenance
        torch.backends.cuda.matmul.allow_tf32 = False
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
        # Freeze the complete installed dependency inventory for this run.
        from importlib.metadata import distributions
        inventory = sorted((d.metadata["Name"], d.version) for d in distributions() if d.metadata["Name"])
        (work / "dependency_versions.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
        functions = dict(baseline=load(work / "upstream_attention.py", "upstream_base_" + work.name),
                         clean=load(work / "upstream_attention_warps2.py", "upstream_clean_" + work.name))
        rng = random.Random(20261103)
        for index, job in enumerate(study.jobs()):
            base.BLOCK = job["page"]
            kwargs, reference = base.fixture(job["spec"], 20261102 + index)
            expected = 2 if len(job["spec"]) == 1 and 128 <= job["spec"][0][0] <= 2001 else 4
            row = dict(**job, seed=20261102 + index, correctness={}, launches={})
            for name, fn in functions.items():
                row["correctness"][name] = base.validate(fn, kwargs, reference)
                row["launches"][name] = launch_metadata(fn, kwargs)
                if row["launches"][name]["num_warps"] != (expected if name == "clean" else 4):
                    raise AssertionError("Unexpected launch policy")
            row["timings"] = study.measure(functions, kwargs, reference, rng)
            report["jobs"].append(row)
            (destination / "checkpoint.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            timing = row["timings"]["variants"]
            print(f"{index+1}/28 {job['name']} PASS clean_warps={expected} "
                  f"baseline={timing['baseline']['median_us']:.3f}us "
                  f"clean={timing['clean']['median_us']:.3f}us "
                  f"speedup={timing['clean']['paired_speedup_median']:.3f}x", flush=True)
            del kwargs, reference
        report["status"] = "PASS"
    except BaseException:
        report["status"] = "FAIL"
        report["error"] = traceback.format_exc()
        raise
    finally:
        report["installed_source_unchanged"] = installed_path.read_bytes() == installed
        if not report["installed_source_unchanged"]:
            report["status"] = "FAIL"
        (work / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        manifest = {p.name: sha(p.read_bytes()) for p in work.iterdir() if p.is_file()}
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for p in work.iterdir():
            if p.is_file():
                shutil.copy2(p, destination / p.name)
        for name, expected in manifest.items():
            if sha((destination / name).read_bytes()) != expected:
                raise RuntimeError("Backup mismatch: " + name)
        exports = args.output_root / "exports"
        exports.mkdir(exist_ok=True)
        exported = exports / (stamp + ".zip")
        members = {stamp + "/" + name: expected for name, expected in manifest.items()}
        members[stamp + "/manifest.json"] = sha((work / "manifest.json").read_bytes())
        with zipfile.ZipFile(exported, "w", zipfile.ZIP_DEFLATED) as z:
            for name in members:
                z.write(work / Path(name).name, name)
            z.writestr("archive_manifest.json", json.dumps(dict(files=members), indent=2))
        with zipfile.ZipFile(exported) as z:
            assert all(sha(z.read(name)) == expected for name, expected in members.items())
        print("status:", report["status"], flush=True)
        print("installed source unchanged:", report["installed_source_unchanged"], flush=True)
        print("export_zip:", exported, flush=True)
        print("export_zip_sha256:", sha(exported.read_bytes()), flush=True)
        print("backup SHA256 verification: PASS", flush=True)


if __name__ == "__main__":
    main()
