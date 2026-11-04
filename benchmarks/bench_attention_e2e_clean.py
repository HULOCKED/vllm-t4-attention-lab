"""Independent diverse-input A/B/A repeat of the log-free SM75 candidate.

The Colab bundle includes the frozen first-run helpers. Real server launch
selection is verified via a short GPU trace BEFORE timed requests; the
profiler is stopped before measurement. Installed source is restored.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
from importlib.metadata import distribution, version
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

import requests
import bench_attention_e2e as base

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from kernels import attention_sm75_policy as policy


REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
STYLES = ("english", "chinese", "code")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def workload(tokenizer, rounds):
    texts = {
        "english": "\n".join(f"Request {i}: Explain how an inference engine schedules queries, stores keys and values, and checks numerical accuracy before deploying an optimization." for i in range(256)),
        "chinese": "\n".join(f"第{i}步：分析推理请求的执行时间，检查分页缓存与因果遮罩，比较不同线程配置的正确性和性能，并记录可以复现的实验条件。" for i in range(256)),
        "code": "\n".join(f"def validate_step_{i}(query, cache):\n    values = cache.read(query.position)\n    assert values.isfinite()\n    return attention(query, values)\n" for i in range(256)),
    }
    cases = {}
    for style_index, style in enumerate(STYLES):
        pool = tokenizer.encode(texts[style], add_special_tokens=False)
        for length in base.LENGTHS:
            start = (length * 13 + style_index * 17) % 512
            tokens = pool[start:start + length]
            if len(tokens) != length:
                raise ValueError("Token pool is too short")
            key = f"{style}_{length}"
            cases[key] = dict(style=style, prompt_tokens=length, token_ids=tokens)
    rng = random.Random(20261101)
    order = []
    for _ in range(rounds):
        batch = list(cases)
        rng.shuffle(batch)
        order.extend(batch)
    return dict(model=base.MODEL, revision=REVISION, cases=cases, measured_order=order,
                rounds_per_case=rounds, max_tokens=1, prefix_caching=False)


def inspect_attention_trace(trace, expected_threads, expected_calls=24):
    events = [e for e in trace["traceEvents"] if e.get("cat") == "kernel"
              and e.get("ph") == "X" and "kernel_unified_attention" in e.get("name", "")]
    if len(events) != expected_calls:
        raise RuntimeError(f"Expected {expected_calls} attention GPU calls, got {len(events)}")
    resources = []
    for event in events:
        args = event["args"]
        block = args.get("block")
        if not block or math.prod(block) != expected_threads:
            raise RuntimeError(f"Actual server launch mismatch: expected {expected_threads} threads; {args}")
        resources.append(dict(block=block, registers_per_thread=args.get("registers per thread"),
            shared_bytes=args.get("shared memory"), static_occupancy=args.get("occupancy"),
            estimated_occupancy_percent=args.get("est. achieved occupancy %")))
    return resources


def profile_launch(session, url, case, directory, work, phase_name, expected_threads):
    response = session.post(url + "/start_profile", timeout=60)
    response.raise_for_status()
    try:
        sample = base.generate(session, url, case["token_ids"], 1, work, phase_name + "_profile")
    finally:
        response = session.post(url + "/stop_profile", timeout=180)
        response.raise_for_status()
    deadline = time.monotonic() + 30
    while True:
        traces = sorted(directory.rglob("*.pt.trace.json.gz"))
        if traces:
            try:
                trace = json.loads(gzip.decompress(traces[-1].read_bytes()))
                break
            except (EOFError, OSError, json.JSONDecodeError):
                pass
        if time.monotonic() > deadline:
            raise RuntimeError("No complete GPU trace after stop_profile")
        time.sleep(0.5)
    resources = inspect_attention_trace(trace, expected_threads)
    first = resources[0]
    print(f"{phase_name}: real-server GPU proof PASS, 24 attention calls, "
          f"threads/block={expected_threads}, registers/thread={first['registers_per_thread']}, "
          f"static_active_blocks/SM={(first['static_occupancy'] or {}).get('activeBlocksPerMultiprocessor')}", flush=True)
    return dict(status="PASS", profiler_stopped_before_timing=True, trace=str(traces[-1].relative_to(work)),
                output=sample, attention_resources=resources)


def run_phase(name, command, work, data, report, port):
    if base.port_busy(port):
        raise RuntimeError("Requested port is occupied; no unrelated service will be stopped")
    profile_dir = work / f"{name}_profile"
    profile_dir.mkdir()
    config = dict(profiler="torch", torch_profiler_dir=str(profile_dir),
                  torch_profiler_record_shapes=False, torch_profiler_with_stack=False,
                  torch_profiler_dump_cuda_time_total=True, ignore_frontend=True)
    actual_command = command + ["--profiler-config", json.dumps(config)]
    row = dict(command=actual_command, warmup=[], requests=[], phase_started_utc=utc_now())
    report["phases"][name] = row
    log = work / f"{name}_server.log"
    url = f"http://127.0.0.1:{port}"
    session = requests.Session()
    session.trust_env = False
    print(f"\n=== {name}: starting server ===", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        environment = os.environ.copy()
        environment["VLLM_LOGGING_LEVEL"] = "INFO"
        process = subprocess.Popen(actual_command, stdout=stream, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True, env=environment)
        try:
            started, message_at = time.monotonic(), time.monotonic() + 30
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"{name}: server exited with {process.returncode}")
                try:
                    if session.get(url + "/health", timeout=2).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                if time.monotonic() - started > 600:
                    raise TimeoutError("Server startup exceeded 600 seconds")
                if time.monotonic() >= message_at:
                    print(f"{name}: waiting for startup ({time.monotonic() - started:.0f}s)", flush=True)
                    message_at += 30
                time.sleep(1)
            print(f"{name}: health 200; warmup and launch verification", flush=True)
            # First pass compiles each shape; the second is after profiler teardown.
            for case_id, case in data["cases"].items():
                output = base.generate(session, url, case["token_ids"], 1, work, name + "_warm1_" + case_id)
                row["warmup"].append(dict(output, case_id=case_id))
            row["decode_smoke"] = base.generate(session, url, data["cases"]["english_128"]["token_ids"], 16, work, name + "_decode")
            row["launch_proof"] = profile_launch(session, url, data["cases"]["english_964"], profile_dir,
                                                 work, name, 64 if name == "B_warps2" else 128)
            for case_id, case in data["cases"].items():
                output = base.generate(session, url, case["token_ids"], 1, work, name + "_warm2_" + case_id)
                row["warmup"].append(dict(output, case_id=case_id))
            row["untimed_completion_count"] = len(row["warmup"]) + 2
            row["timed_start_utc"] = utc_now()
            print(f"{name}: profiler stopped, warmup finished; timed requests begin", flush=True)
            for index, case_id in enumerate(data["measured_order"]):
                case = data["cases"][case_id]
                before = utc_now()
                output = base.generate(session, url, case["token_ids"], 1, work, f"{name}_{index}")
                row["requests"].append(dict(output, case_id=case_id, style=case["style"],
                    request_index=index, started_utc=before, finished_utc=utc_now()))
                (work / f"{name}_responses.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
                if (index + 1) % len(data["cases"]) == 0:
                    print(f"{name}: {index + 1}/{len(data['measured_order'])} timed requests", flush=True)
            row["timed_end_utc"] = utc_now()
        except BaseException:
            stream.flush()
            print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-45:]), flush=True)
            raise
        finally:
            base.stop_owned(process)
            session.close()
    text = log.read_text(encoding="utf-8", errors="replace")
    if "Using AttentionBackendEnum.TRITON_ATTN backend." not in text:
        raise RuntimeError("Requested attention backend was not confirmed")
    if base.MARKER in text:
        raise RuntimeError("An old instrumented candidate unexpectedly ran")
    row["phase_finished_utc"] = utc_now()
    (work / f"{name}_responses.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    time.sleep(2)


def summarize(report, data):
    for name, phase in report["phases"].items():
        if [r["case_id"] for r in phase["requests"]] != data["measured_order"]:
            raise AssertionError(f"Request order differs in {name}")
    base.summarize(report)
    reference = report["phases"]["A1_baseline"]
    maximum = report["output_check"]["max_selected_logprob_abs_error"]
    for name in ("B_warps2", "A2_restored"):
        actual = report["phases"][name]
        pairs = list(zip(reference["warmup"], actual["warmup"]))
        pairs.append((reference["launch_proof"]["output"], actual["launch_proof"]["output"]))
        for a, b in pairs:
            if a["token_ids"] != b["token_ids"]:
                raise AssertionError("Warmup/profiler token mismatch")
            for x, y in zip(a["logprobs"], b["logprobs"]):
                maximum = max(maximum, abs(x - y))
                if abs(x - y) > base.LOGPROB_ATOL:
                    raise AssertionError("Warmup/profiler logprob mismatch")
    report["output_check"].update(max_selected_logprob_abs_error=maximum, includes_warmup_and_profile=True)
    report["by_case_summary"] = []
    print("\n=== CONTENT-SPECIFIC SUMMARY ===", flush=True)
    for case_id in data["cases"]:
        medians = {name: statistics.median(r["latency_ms"] for r in phase["requests"] if r["case_id"] == case_id)
                   for name, phase in report["phases"].items()}
        ratio = ((medians["A1_baseline"] + medians["A2_restored"]) / 2) / medians["B_warps2"]
        report["by_case_summary"].append(dict(case_id=case_id, medians_ms=medians, speedup=ratio))
        print(f"{case_id:15s} speedup={ratio:.3f}x", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4, help="repeats per content/length case")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.rounds < 4 or not args.output_root.is_dir():
        raise ValueError("Need an existing output root and at least 4 rounds")
    if base.port_busy(args.port):
        raise RuntimeError("Port is occupied; existing processes will not be stopped")
    if version("vllm") != "0.32.0" or version("triton") != "3.7.1" or version("torch") != "2.13.0+cu130":
        raise RuntimeError("Repeat requires the same vLLM/PyTorch/Triton versions as the first run")
    source = Path(distribution("vllm").locate_file("vllm/v1/attention/ops/triton_unified_attention.py"))
    original = source.read_bytes()
    candidate = policy.make_clean_patch(original)
    if policy.guard_ast("def guard():\n" + base.PATCH) != policy.guard_ast(candidate.decode()):
        raise AssertionError("Clean guard differs from the previously tested scope")
    guard_tests = base.guard_self_test()
    stamp = datetime.now(timezone.utc).strftime("attention_clean_repeat_%Y%m%d_%H%M%S_%f_utc")
    work = Path(tempfile.mkdtemp(prefix="attention_clean_repeat_"))
    destination = args.output_root / stamp
    parent = Path(__file__).resolve().parent
    for path in (Path(__file__), Path(base.__file__), Path(policy.__file__),
                 parent / "bench_attention_warps.py", parent / "probe_attention_policy.py"):
        shutil.copy2(path, work / path.name)
    (work / "attention_original.py").write_bytes(original)
    (work / "attention_clean_warps2.py").write_bytes(candidate)
    report = dict(status="RUNNING", schema="clean_repeat_v1", model=base.MODEL, model_revision=REVISION,
                  packages={name: version(name) for name in ("vllm", "torch", "triton", "transformers")},
                  source_sha256=hashlib.sha256(original).hexdigest(), candidate_sha256=hashlib.sha256(candidate).hexdigest(),
                  candidate_style="same scope, experimental per-shape logging removed", scope_guard_tests=guard_tests,
                  guard_ast_matches_first_candidate=True, phases={}, rounds_per_case=args.rounds,
                  metric="warm single-output-token non-streaming HTTP round trip, concurrency=1",
                  output_logprob_atol=base.LOGPROB_ATOL, independent_session=False)

    def on_signal(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}; restoring source")

    signal.signal(signal.SIGTERM, on_signal)
    try:
        print("Clean guard CPU checks: PASS", guard_tests, flush=True)
        print("New run in the existing session; this is not an independent-session hardware replication.", flush=True)
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
        source.write_bytes(candidate)
        try:
            subprocess.run([sys.executable, "-u", str(parent / "probe_attention_policy.py"),
                "--expected-sha256", report["candidate_sha256"], "--output", str(work / "preflight.json")], check=True)
        finally:
            if source.read_bytes() not in (original, candidate):
                raise RuntimeError("Unexpected source edit during preflight; refusing overwrite")
            source.write_bytes(original)
        report["preflight"] = json.loads((work / "preflight.json").read_text())
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(base.MODEL, revision=REVISION, trust_remote_code=False)
        data = workload(tokenizer, args.rounds)
        (work / "workload.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        report["workload_sha256"] = hashlib.sha256((work / "workload.json").read_bytes()).hexdigest()
        report["samples_per_length_per_phase"] = args.rounds * len(STYLES)
        executable = Path(sys.executable).parent / "vllm"
        command = [str(executable), "serve", base.MODEL, "--revision", REVISION,
                   "--tokenizer-revision", REVISION, "--host", "127.0.0.1", "--port", str(args.port),
                   "--dtype", "half", "--max-model-len", "2048", "--max-num-seqs", "8",
                   "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", "0.8",
                   "--attention-backend", "TRITON_ATTN", "--block-size", "16",
                   "--no-enable-prefix-caching", "--generation-config", "vllm", "--seed", "0"]
        report["base_command"] = command
        for name, selected in (("A1_baseline", original), ("B_warps2", candidate), ("A2_restored", original)):
            if source.read_bytes() not in (original, candidate):
                raise RuntimeError("Unexpected concurrent source edit")
            source.write_bytes(selected)
            run_phase(name, command, work, data, report, args.port)
            (work / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        summarize(report, data)
        report["status"] = "PASS"
    except BaseException:
        report["status"] = "FAIL"
        report["error"] = traceback.format_exc()
        raise
    finally:
        if source.read_bytes() in (original, candidate):
            source.write_bytes(original)
        report["source_restored"] = source.read_bytes() == original
        if not report["source_restored"]:
            report["status"] = "FAIL"
        (work / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        paths = [p for p in work.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        manifest = {str(p.relative_to(work)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        shutil.copytree(work, destination, ignore=shutil.ignore_patterns("__pycache__"))
        for name, expected in manifest.items():
            if hashlib.sha256((destination / name).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Backup mismatch: {name}")
        print("status:", report["status"], flush=True)
        print("source restored:", report["source_restored"], flush=True)
        print("saved:", destination, flush=True)
        print("backup SHA256 verification: PASS", flush=True)
        exports = args.output_root / "exports"
        exports.mkdir(exist_ok=True)
        exported = exports / f"{stamp}.zip"
        exported_files = {f"{stamp}/{name}": expected for name, expected in manifest.items()}
        exported_files[f"{stamp}/manifest.json"] = hashlib.sha256((destination / "manifest.json").read_bytes()).hexdigest()
        with zipfile.ZipFile(exported, "w", zipfile.ZIP_DEFLATED) as z:
            for name in exported_files:
                z.write(destination / str(Path(name).relative_to(stamp)), name)
            z.writestr("archive_manifest.json", json.dumps(dict(files=exported_files), indent=2))
        with zipfile.ZipFile(exported) as z:
            for name, expected in exported_files.items():
                if hashlib.sha256(z.read(name)).hexdigest() != expected:
                    raise RuntimeError(f"Export ZIP mismatch: {name}")
        print("export_zip:", exported, flush=True)
        print("export_zip_sha256:", hashlib.sha256(exported.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
