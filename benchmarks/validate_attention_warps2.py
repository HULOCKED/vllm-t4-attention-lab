"""Expand the isolated T4 warps=2 experiment without editing installed vLLM.

Requires bench_attention_warps.py beside this script. Compilation metadata
describes static resources; it does not measure achieved GPU occupancy.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import traceback

import torch
import triton
import vllm

import bench_attention_warps as base


def jobs():
    result = []

    def add(name, spec, seed, block=16, layout="BHND", contiguous_q=False, timed=False):
        result.append(dict(name=name, spec=spec, seed=seed, block=block,
                           layout=layout, contiguous_q=contiguous_q, timed=timed))

    for i, length in enumerate((2, 3, 17, 33, 127, 128, 512, 951, 953, 964, 1024, 2001)):
        add(f"q{length}", [(length, 0)], 20261030 + i, timed=length >= 128)
    add("prefix", [(127, 65)], 20261050)
    add("mixed_prefix", [(3, 5), (17, 19)], 20261051)
    for length in (951, 964, 2001):
        add(f"q{length}_seed2", [(length, 0)], 20261130 + length)
        add(f"q{length}_block32", [(length, 0)], 20261230 + length, block=32, timed=True)
        add(f"q{length}_BNHD", [(length, 0)], 20261330 + length,
            layout="BNHD", contiguous_q=True, timed=True)
    return result


def make_fixture(job):
    previous = base.BLOCK
    try:
        base.BLOCK = job["block"]
        kwargs, reference = base.fixture(job["spec"], job["seed"])
    finally:
        base.BLOCK = previous
    if job["layout"] == "BNHD":
        packed = torch.cat((kwargs["k"], kwargs["v"]), dim=-1).contiguous()
        kwargs["k"], kwargs["v"] = packed.split(base.D, dim=-1)
    if job["contiguous_q"]:
        kwargs["q"] = kwargs["q"].contiguous()
    return kwargs, reference


def compiled_resources(fn, kwargs, work, label):
    """Observe one real launch, then restore the module's JIT kernel object."""
    namespace = fn.__globals__
    real = namespace["kernel_unified_attention"]
    details = {}

    class Observer:
        def __getitem__(self, grid):
            launch = real[grid]

            def observed(*args, **launch_kwargs):
                kernel = launch(*args, **launch_kwargs)
                metadata = getattr(kernel, "metadata", None)
                details.update(grid=list(grid),
                    num_warps=getattr(metadata, "num_warps", None),
                    num_stages=getattr(metadata, "num_stages", None),
                    shared_bytes=getattr(metadata, "shared", None),
                    registers_per_thread=getattr(kernel, "n_regs", None),
                    triton_n_spills=getattr(kernel, "n_spills", None),
                    block_m=launch_kwargs.get("BLOCK_M"),
                    block_q=launch_kwargs.get("BLOCK_Q"),
                    tile_size=launch_kwargs.get("TILE_SIZE"),
                    block_size=launch_kwargs.get("BLOCK_SIZE"))
                assembly = getattr(kernel, "asm", {})
                ptx = assembly.get("ptx")
                if isinstance(ptx, str):
                    path = work / f"{label}.ptx"
                    path.write_text(ptx, encoding="utf-8")
                    details["ptx_file"] = path.name
                return kernel

            return observed

    namespace["kernel_unified_attention"] = Observer()
    try:
        fn(**kwargs)
        torch.cuda.synchronize()
    finally:
        namespace["kernel_unified_attention"] = real
    return details


def measure(functions, kwargs, reference, rng):
    graphs = {name: base.capture(fn, kwargs, 8) for name, fn in functions.items()}
    samples, orders = {name: [] for name in graphs}, []
    for _ in range(7):
        order = list(graphs)
        rng.shuffle(order)
        orders.append(order)
        for name in order:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(2):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / 16)
            base.errors(kwargs, reference)
    baseline = samples["baseline"]
    rows = {}
    for name, values in samples.items():
        ratios = [a / b for a, b in zip(baseline, values)]
        rows[name] = dict(samples_us=values, median_us=statistics.median(values),
                          min_us=min(values), max_us=max(values), paired_speedups=ratios,
                          median_paired_speedup=statistics.median(ratios))
    return dict(rows=rows, orders=orders)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if not args.output_root.is_dir():
        raise RuntimeError("Output root must already exist")
    stamp = datetime.now(timezone.utc).strftime("attention_warps2_validation_%Y%m%d_%H%M%S_%f_utc")
    destination = args.output_root / stamp
    work = Path(tempfile.mkdtemp(prefix="attention_warps2_validation_"))
    for path in (Path(__file__), Path(base.__file__)):
        shutil.copy2(path, work / path.name)
    source_path = Path(base.original.__file__)
    original_bytes = source_path.read_bytes()
    (work / "attention_baseline.py").write_bytes(original_bytes)
    report = dict(status="RUNNING", python=sys.version, vllm=vllm.__version__,
                  torch=torch.__version__, cuda=torch.version.cuda, triton=triton.__version__,
                  source_sha256=hashlib.sha256(original_bytes).hexdigest(),
                  atol=base.ATOL, rtol=base.RTOL, correctness_repeats=3,
                  graph_calls=8, replays_per_sample=2, rounds=7,
                  timing="CUDA event GPU microseconds per attention call in graph replay",
                  jobs=[])
    try:
        assert vllm.__version__ == "0.32.0", "Expected vLLM 0.32.0"
        assert torch.cuda.is_available(), "CUDA unavailable"
        assert torch.cuda.get_device_capability() == (7, 5), "Expected SM75"
        report["gpu"] = torch.cuda.get_device_name(0)
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
        baseline_path = Path("/content/attention_baseline") / source_path.name
        if not baseline_path.is_file() or baseline_path.read_bytes() != original_bytes:
            raise RuntimeError("Installed source must match the saved baseline")
        torch.backends.cuda.matmul.allow_tf32 = False
        functions = dict(baseline=base.original.unified_attention,
                         warps_2=base.variant(original_bytes.decode("utf-8"), work, 2))
        rng = random.Random(20261031)
        all_jobs = jobs()
        for index, job in enumerate(all_jobs, 1):
            print(f"\n=== {index}/{len(all_jobs)} {job['name']} "
                  f"block={job['block']} layout={job['layout']} seed={job['seed']} ===", flush=True)
            kwargs, reference = make_fixture(job)
            row = dict(job, strides={name: list(kwargs[name].stride()) for name in ("q", "k", "v")},
                       correctness={}, resources={})
            report["jobs"].append(row)
            for name, fn in functions.items():
                row["correctness"][name] = base.validate(fn, kwargs, reference)
                print(f"{name}: {row['correctness'][name]} PASS", flush=True)
            if job["name"] in {"q951", "q951_block32", "q951_BNHD"}:
                for name, fn in functions.items():
                    detail = compiled_resources(fn, kwargs, work, f"{job['name']}_{name}")
                    row["resources"][name] = detail
                    base.errors(kwargs, reference)
                    print(f"resources {name}: {detail}", flush=True)
            if job["timed"]:
                row["timing"] = measure(functions, kwargs, reference, rng)
                a, b = (row["timing"]["rows"][name] for name in ("baseline", "warps_2"))
                print(f"TIMING {job['name']}: baseline={a['median_us']:.3f} us, "
                      f"warps2={b['median_us']:.3f} us, "
                      f"paired_speedup={b['median_paired_speedup']:.3f}x", flush=True)
            # Keep a local checkpoint if a later case fails or the process is stopped.
            (work / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            del kwargs, reference
        report["status"] = "PASS"
        print("\n=== COMPACT TIMING SUMMARY ===", flush=True)
        for row in report["jobs"]:
            if "timing" in row:
                a, b = (row["timing"]["rows"][name] for name in ("baseline", "warps_2"))
                print(f"{row['name']:20s} baseline={a['median_us']:.3f} us "
                      f"warps2={b['median_us']:.3f} us "
                      f"speedup={b['median_paired_speedup']:.3f}x", flush=True)
    except Exception:
        report["status"] = "FAIL"
        report["error"] = traceback.format_exc()
        raise
    finally:
        report["installed_source_unchanged"] = source_path.read_bytes() == original_bytes
        if not report["installed_source_unchanged"]:
            report["status"] = "FAIL"
        (work / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in work.iterdir() if p.is_file()}
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        shutil.copytree(work, destination)
        for name, expected in manifest.items():
            assert hashlib.sha256((destination / name).read_bytes()).hexdigest() == expected, name
        print("status:", report["status"], flush=True)
        print("saved:", destination, flush=True)
        print("backup SHA256 verification: PASS", flush=True)


if __name__ == "__main__":
    main()
