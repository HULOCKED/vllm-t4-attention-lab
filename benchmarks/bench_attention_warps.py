"""Isolated SM75 attention warp experiment; never edits installed vLLM.

Reports CUDA-Graph GPU time for fixed FP16 GQA fixtures, not serving latency.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
import math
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
from vllm.v1.attention.ops import triton_unified_attention as original


HQ, HK, D, BLOCK = 14, 2, 64, 16
ATOL, RTOL = 0.002, 0.01
SPECS = [[(2, 0)], [(3, 0)], [(17, 0)], [(33, 0)], [(951, 0)],
         [(964, 0)], [(33, 47)], [(3, 5), (17, 19)]]


@torch.inference_mode()
def fixture(spec, seed):
    """Independent dense reference plus strided, randomly paged kernel inputs."""
    torch.manual_seed(seed)
    qlens = [q for q, prefix in spec]
    klens = [q + prefix for q, prefix in spec]
    pages = [(n + BLOCK - 1) // BLOCK for n in klens]
    storage = torch.randn(sum(qlens), (HQ + 2 * HK) * D,
                          device="cuda", dtype=torch.float16)
    q = storage[:, :HQ * D].view(-1, HQ, D)
    packed = torch.randn(sum(pages), HK, BLOCK, 2 * D,
                         device="cuda", dtype=torch.float16)
    k, v = packed.transpose(1, 2).split(D, dim=-1)
    permutation = torch.randperm(sum(pages)).tolist()
    table = torch.zeros(len(spec), max(pages), dtype=torch.int32)
    references, starts = [], [0]
    page_start = 0
    for i, (qlen, prefix) in enumerate(spec):
        klen = qlen + prefix
        ids = permutation[page_start:page_start + pages[i]]
        page_start += pages[i]
        table[i, :pages[i]] = torch.tensor(ids, dtype=torch.int32)
        kd = torch.randn(klen, HK, D, device="cuda", dtype=torch.float16)
        vd = torch.randn_like(kd)
        pos = torch.arange(klen, device="cuda")
        physical = torch.tensor(ids, device="cuda")[pos // BLOCK]
        k[physical, pos % BLOCK] = kd
        v[physical, pos % BLOCK] = vd
        qf = q[starts[-1]:starts[-1] + qlen].float().transpose(0, 1)
        kf = kd.float().repeat_interleave(HQ // HK, dim=1).transpose(0, 1)
        vf = vd.float().repeat_interleave(HQ // HK, dim=1).transpose(0, 1)
        scores = torch.matmul(qf, kf.transpose(-1, -2)) / math.sqrt(D)
        mask = pos[None, :] <= prefix + torch.arange(qlen, device="cuda")[:, None]
        scores.masked_fill_(~mask[None, :, :], float("-inf"))
        references.append(torch.matmul(scores.softmax(-1), vf).transpose(0, 1))
        starts.append(starts[-1] + qlen)
    kwargs = dict(
        q=q, k=k, v=v, out=torch.empty(sum(qlens), HQ, D, device="cuda", dtype=torch.float16),
        cu_seqlens_q=torch.tensor(starts, device="cuda", dtype=torch.int32),
        max_seqlen_q=max(qlens), seqused_k=torch.tensor(klens, device="cuda", dtype=torch.int32),
        max_seqlen_k=max(klens), softmax_scale=1 / math.sqrt(D), causal=True,
        window_size=(-1, -1), block_table=table.to("cuda"), softcap=0.0,
        q_descale=None, k_descale=None, v_descale=None,
    )
    return kwargs, torch.cat(references, dim=0)


def errors(kwargs, reference):
    output = kwargs["out"].float()
    if not torch.isfinite(output).all().item():
        raise AssertionError("Output contains NaN/Inf or unwritten entries")
    difference = (output - reference).abs()
    scaled = (difference / (ATOL + RTOL * reference.abs())).max().item()
    assert scaled <= 1, f"Numerical mismatch: max_scaled_error={scaled}"
    return difference.max().item(), scaled


def validate(fn, kwargs, reference):
    worst_abs = worst_scaled = 0.0
    for _ in range(3):
        kwargs["out"].fill_(float("nan"))
        fn(**kwargs)
        torch.cuda.synchronize()
        absolute, scaled = errors(kwargs, reference)
        worst_abs, worst_scaled = max(worst_abs, absolute), max(worst_scaled, scaled)
    return dict(max_abs_error=worst_abs, max_scaled_error=worst_scaled)


def variant(source, work, warps):
    old = "    launch_num_warps: int | None = None"
    if source.count(old) != 1:
        raise RuntimeError("Expected exactly one launch_num_warps assignment; refusing patch")
    changed = source.replace(old, f"    launch_num_warps: int | None = {warps}", 1)
    path = work / f"attention_warps_{warps}.py"
    path.write_text(changed, encoding="utf-8")
    name = f"attention_warps_{warps}_{work.name}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.unified_attention


def capture(fn, kwargs, calls):
    for _ in range(5):
        fn(**kwargs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn(**kwargs)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    return graph


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if not args.output_root.is_dir():
        raise RuntimeError("Output root must already exist")
    stamp = datetime.now(timezone.utc).strftime("attention_warps_%Y%m%d_%H%M%S_%f_utc")
    work = Path(tempfile.mkdtemp(prefix="attention_warps_"))
    destination = args.output_root / stamp
    shutil.copy2(__file__, work / Path(__file__).name)
    source_path = Path(original.__file__)
    original_bytes = source_path.read_bytes()
    shutil.copy2(source_path, work / "attention_baseline.py")
    report = dict(status="RUNNING", torch=torch.__version__, triton=triton.__version__,
                  vllm=vllm.__version__, python=sys.version, cuda=torch.version.cuda,
                  source_sha256=hashlib.sha256(original_bytes).hexdigest(),
                  atol=ATOL, rtol=RTOL, correctness={}, skipped={}, benchmarks=[],
                  timing="CUDA events around graph replay; microseconds per attention call",
                  calls_per_graph=8, replays_per_sample=2, rounds=7)
    try:
        assert vllm.__version__ == "0.32.0", "Expected vLLM 0.32.0"
        assert torch.cuda.is_available(), "CUDA unavailable"
        assert torch.cuda.get_device_capability() == (7, 5), "This experiment targets SM75"
        report.update(gpu=torch.cuda.get_device_name(0), capability=[7, 5])
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        saved = Path("/content/attention_baseline") / source_path.name
        if not saved.is_file() or saved.read_bytes() != original_bytes:
            raise RuntimeError("Installed source must match the saved unmodified baseline")
        functions = {"baseline": original.unified_attention}
        for warps in (4, 8, 2):
            functions[f"warps_{warps}"] = variant(original_bytes.decode("utf-8"), work, warps)
        fixtures = [fixture(spec, 20261030 + i) for i, spec in enumerate(SPECS)]
        for name, fn in list(functions.items()):
            print(f"=== correctness: {name} ===", flush=True)
            rows = report["correctness"][name] = []
            try:
                for spec, (kwargs, reference) in zip(SPECS, fixtures):
                    inspect.signature(fn).bind(**kwargs)
                    row = dict(spec=spec, **validate(fn, kwargs, reference))
                    rows.append(row)
                    print(f"{spec}: abs={row['max_abs_error']:.6g}, "
                          f"scaled={row['max_scaled_error']:.4f} PASS", flush=True)
            except Exception as exc:
                # Compilation/resource failures do not imply a broken CUDA context.
                # Runtime CUDA errors and numerical failures stop the experiment.
                if name != "baseline" and type(exc).__name__ in {"CompilationError", "OutOfResources"}:
                    report["skipped"][name] = traceback.format_exc()
                    del functions[name]
                    print(f"SKIPPED {name}: {type(exc).__name__}: {exc}", flush=True)
                else:
                    raise
        print("=== interleaved CUDA-Graph timings ===", flush=True)
        rng = random.Random(20261030)
        for index in (4, 5):
            kwargs, reference = fixtures[index]
            graphs = {name: capture(fn, kwargs, 8) for name, fn in functions.items()}
            samples = {name: [] for name in graphs}
            for _ in range(7):
                order = list(graphs)
                rng.shuffle(order)
                for name in order:
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(2):
                        graphs[name].replay()
                    end.record()
                    end.synchronize()
                    samples[name].append(start.elapsed_time(end) * 1000 / 16)
                    errors(kwargs, reference)
            base = samples["baseline"]
            table = []
            for name, values in samples.items():
                row = dict(name=name, samples_us=values, median_us=statistics.median(values),
                           min_us=min(values), max_us=max(values),
                           paired_speedups=[a / b for a, b in zip(base, values)])
                row["median_paired_speedup"] = statistics.median(row["paired_speedups"])
                table.append(row)
                print(f"q={SPECS[index][0][0]} {name:9s} "
                      f"median={row['median_us']:.3f} us "
                      f"range=[{row['min_us']:.3f}, {row['max_us']:.3f}] "
                      f"paired_speedup={row['median_paired_speedup']:.3f}x", flush=True)
            report["benchmarks"].append(dict(spec=SPECS[index], rows=table,
                q_stride=list(kwargs["q"].stride()), k_stride=list(kwargs["k"].stride()),
                v_stride=list(kwargs["v"].stride())))
            del graphs
        report["status"] = "PASS"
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
