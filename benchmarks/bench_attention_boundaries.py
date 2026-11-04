"""Isolated T4 query-boundary/prefix study. Never edits installed vLLM."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import traceback
import zipfile

import torch
import triton
import vllm
import bench_attention_warps as base
from probe_attention_policy import launch_metadata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernels import attention_sm75_policy as policy


def jobs():
    rows = [dict(name=f"q{q}", spec=[(q, 0)], page=16) for q in
            (1, 64, 127, 128, 129, 192, 256, 384, 511, 512, 513, 768, 964, 1024, 2001, 2002)]
    rows += [dict(name=f"q{q}_prefix{p}", spec=[(q, p)], page=16)
             for q, p in ((128, 1), (128, 127), (128, 2048), (512, 65), (512, 2048),
                          (964, 37), (964, 2048), (2001, 47), (2001, 2048))]
    rows += [dict(name=f"q{q}_prefix{p}_page32", spec=[(q, p)], page=32)
             for q, p in ((128, 127), (964, 2048))]
    rows += [dict(name="multi_fallback", spec=[(128, 0), (129, 65)], page=16)]
    return rows


def load_candidate(data, work):
    path = work / "attention_clean_warps2.py"
    path.write_bytes(data)
    name = "attention_clean_boundary_" + work.name
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.unified_attention


def measure(functions, kwargs, reference, rng):
    graphs = {name: base.capture(fn, kwargs, 8) for name, fn in functions.items()}
    samples, orders = {name: [] for name in functions}, []
    for _ in range(7):
        order = list(graphs)
        rng.shuffle(order)
        orders.append(order)
        for name in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(2):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / 16)
            base.errors(kwargs, reference)
    return dict(orders=orders, variants={name: dict(samples_us=values,
        median_us=statistics.median(values), min_us=min(values), max_us=max(values),
        paired_speedup_median=statistics.median(a / b for a, b in zip(samples["baseline"], values)))
        for name, values in samples.items()})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if not args.output_root.is_dir():
        raise RuntimeError("Mount the backup directory before running")
    if (vllm.__version__, torch.__version__, triton.__version__) != ("0.32.0", "2.13.0+cu130", "3.7.1"):
        raise RuntimeError("Pinned package versions required")
    if torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("SM75 required")
    source_path = Path(base.original.__file__)
    original = source_path.read_bytes()
    clean = policy.make_clean_patch(original)
    stamp = datetime.now(timezone.utc).strftime("attention_boundaries_%Y%m%d_%H%M%S_%f_utc")
    work = Path(tempfile.mkdtemp(prefix="attention_boundaries_"))
    destination = args.output_root / stamp
    destination.mkdir()
    files = [Path(__file__), Path(base.__file__), Path(policy.__file__),
             Path(__file__).with_name("probe_attention_policy.py")]
    for path in files:
        shutil.copy2(path, work / path.name)
    (work / "attention_original.py").write_bytes(original)
    report = dict(status="RUNNING", schema="attention_boundaries_v1", gpu=torch.cuda.get_device_name(),
        packages=dict(vllm=vllm.__version__, torch=torch.__version__, triton=triton.__version__),
        source_sha256=hashlib.sha256(original).hexdigest(), candidate_sha256=hashlib.sha256(clean).hexdigest(),
        metric="CUDA Graph GPU microseconds per isolated attention call; not HTTP latency",
        atol=base.ATOL, rtol=base.RTOL, rounds=7, calls_per_graph=8, replays_per_sample=2,
        forced2_scope="diagnostic only, including shapes outside the clean guard", jobs=[])
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
        functions = dict(baseline=base.original.unified_attention,
                         clean=load_candidate(clean, work),
                         forced2=base.variant(original.decode(), work, 2))
        rng = random.Random(20261102)
        for index, job in enumerate(jobs()):
            base.BLOCK = job["page"]
            kwargs, reference = base.fixture(job["spec"], 20261102 + index)
            row = dict(**job, seed=20261102 + index, correctness={}, launches={})
            expected_clean = 2 if len(job["spec"]) == 1 and 128 <= job["spec"][0][0] <= 2001 else 4
            for name, fn in functions.items():
                row["correctness"][name] = base.validate(fn, kwargs, reference)
                row["launches"][name] = launch_metadata(fn, kwargs)
                expected = dict(baseline=4, clean=expected_clean, forced2=2)[name]
                if row["launches"][name]["num_warps"] != expected:
                    raise AssertionError(f"Unexpected launch: {job['name']} {name}")
            row["timings"] = measure(functions, kwargs, reference, rng)
            report["jobs"].append(row)
            text = json.dumps(report, indent=2, allow_nan=False)
            (work / "report.json").write_text(text, encoding="utf-8")
            (destination / "checkpoint.json").write_text(text, encoding="utf-8")
            timing = row["timings"]["variants"]
            print(f"{index+1}/{len(jobs())} {job['name']} PASS clean_warps={expected_clean} "
                  f"baseline={timing['baseline']['median_us']:.3f}us "
                  f"clean={timing['clean']['median_us']:.3f}us "
                  f"forced2={timing['forced2']['median_us']:.3f}us "
                  f"clean_speedup={timing['clean']['paired_speedup_median']:.3f}x", flush=True)
            del kwargs, reference
        report["status"] = "PASS"
    except BaseException:
        report["status"] = "FAIL"
        report["error"] = traceback.format_exc()
        raise
    finally:
        report["installed_source_unchanged"] = source_path.read_bytes() == original
        if not report["installed_source_unchanged"]:
            report["status"] = "FAIL"
        (work / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in work.iterdir() if p.is_file()}
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for path in work.iterdir():
            if path.is_file():
                shutil.copy2(path, destination / path.name)
        for name, sha in manifest.items():
            if hashlib.sha256((destination / name).read_bytes()).hexdigest() != sha:
                raise RuntimeError(f"Backup mismatch: {name}")
        exports = args.output_root / "exports"
        exports.mkdir(exist_ok=True)
        exported = exports / f"{stamp}.zip"
        members = {f"{stamp}/{name}": sha for name, sha in manifest.items()}
        members[f"{stamp}/manifest.json"] = hashlib.sha256((work / "manifest.json").read_bytes()).hexdigest()
        with zipfile.ZipFile(exported, "w", zipfile.ZIP_DEFLATED) as z:
            for name in members:
                z.write(work / Path(name).name, name)
            z.writestr("archive_manifest.json", json.dumps(dict(files=members), indent=2))
        with zipfile.ZipFile(exported) as z:
            for name, sha in members.items():
                assert hashlib.sha256(z.read(name)).hexdigest() == sha
        print("status:", report["status"], flush=True)
        print("installed source unchanged:", report["installed_source_unchanged"], flush=True)
        print("export_zip:", exported, flush=True)
        print("export_zip_sha256:", hashlib.sha256(exported.read_bytes()).hexdigest(), flush=True)
        print("backup SHA256 verification: PASS", flush=True)


if __name__ == "__main__":
    main()
