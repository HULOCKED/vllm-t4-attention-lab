"""Scoped SM75 attention patch and warm single-token HTTP A/B/A experiment.

Only the server processes started here are terminated. The installed source
is restored on normal completion and handled exceptions/signals. Hard kills
cannot run cleanup; the original source is also saved in both local/Drive
artifacts. No profiler is active during HTTP timings.
"""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distribution, version
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

import requests


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LENGTHS = (128, 512, 964, 2001)
MARKER = "T4_WARPS2_PREFILL_ACTIVE"
LOGPROB_ATOL = 0.01
PATCH = '''
    # Experiment: SM75 FP16 Qwen-shaped single-sequence causal prefill only.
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
        _key = (max_seqlen_q, block_size, q.stride(), k.stride(), v.stride())
        _seen = globals().setdefault("_t4_warps2_seen", set())
        if _key not in _seen:
            logger.info("T4_WARPS2_PREFILL_ACTIVE qlen=%s block=%s q_stride=%s k_stride=%s v_stride=%s",
                        *_key)
            _seen.add(_key)
'''


def make_patch(source):
    anchor = "    launch_num_stages: int | None = None"
    if source.count(anchor) != 1:
        raise RuntimeError("Expected one launch_num_stages anchor; refusing source edit")
    changed = source.replace(anchor, anchor + "\n" + PATCH, 1)
    ast.parse(changed)
    return changed


def guard_self_test():
    tree = ast.parse("def guard():\n" + PATCH)
    expression = next(n.value for n in tree.body[0].body
                      if isinstance(n, ast.Assign) and any(
                          isinstance(t, ast.Name) and t.id == "_t4_warps2_prefill" for t in n.targets))
    code = compile(ast.Expression(expression), "scope_guard", "eval")

    def scope(capability=(7, 5)):
        device = SimpleNamespace(type="cuda")
        tensor = lambda: SimpleNamespace(dtype="fp16", device=device)
        return dict(num_query_heads=14, num_kv_heads=2, head_size=64,
                    num_seqs=1, max_seqlen_q=964, block_size=16,
                    q=tensor(), k=tensor(), v=tensor(), out=tensor(),
                    use_causal=True, use_per_seq_causal=False,
                    window_size=(-1, -1), softcap=0, alibi_slopes=None,
                    qq_bias=None, sinks=None, mm_prefix_range=None, rswa_window=None,
                    kv_quant_mode=0, output_scale=None, chunk_lookback=-1, use_td=False,
                    KVQuantMode=SimpleNamespace(NONE=0),
                    torch=SimpleNamespace(float16="fp16", cuda=SimpleNamespace(
                        get_device_capability=lambda _: capability)))

    assert eval(code, scope())
    assert not eval(code, scope((8, 0)))
    rejected = dict(num_query_heads=28, num_kv_heads=4, head_size=128, num_seqs=2,
                    max_seqlen_q=1, block_size=64, use_causal=False,
                    use_per_seq_causal=True, window_size=(127, 0), softcap=1,
                    alibi_slopes=object(), qq_bias=object(), sinks=object(),
                    mm_prefix_range=object(), rswa_window=128, kv_quant_mode=1,
                    output_scale=1, chunk_lookback=0, use_td=True,
                    q=SimpleNamespace(dtype="bf16", device=SimpleNamespace(type="cuda")),
                    k=SimpleNamespace(dtype="bf16"), v=SimpleNamespace(dtype="bf16"),
                    out=SimpleNamespace(dtype="fp32"))
    for key, value in rejected.items():
        namespace = scope()
        namespace[key] = value
        assert not eval(code, namespace), key
    for length in (64, 2002, 2048):
        namespace = scope()
        namespace["max_seqlen_q"] = length
        assert not eval(code, namespace), length
    namespace = scope()
    namespace["q"].device.type = "cpu"
    assert not eval(code, namespace)
    return dict(accepted=1, rejected=len(rejected) + 5)


def port_busy(port):
    with socket.socket() as connection:
        connection.settimeout(0.3)
        return connection.connect_ex(("127.0.0.1", port)) == 0


def stop_owned(process):
    # start_new_session=True gives this server its own process group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=10)


def generate(session, url, tokens, max_tokens, work, tag):
    payload = dict(model=MODEL, prompt=tokens, max_tokens=max_tokens,
                   temperature=0, seed=0, ignore_eos=True, logprobs=1,
                   return_token_ids=True, add_special_tokens=False, stream=False)
    start = time.perf_counter_ns()
    response = session.post(url + "/v1/completions", json=payload, timeout=180)
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    if response.status_code != 200:
        (work / f"http_error_{tag}.txt").write_text(response.text, encoding="utf-8")
        raise RuntimeError(f"{tag}: HTTP {response.status_code}: {response.text[:1500]}")
    body = response.json()
    usage, choice = body["usage"], body["choices"][0]
    assert usage["prompt_tokens"] == len(tokens), usage
    assert usage["completion_tokens"] == max_tokens, usage
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    assert cached in (None, 0), f"Unexpected prefix cache hit: {cached}"
    ids = choice.get("token_ids")
    probabilities = (choice.get("logprobs") or {}).get("token_logprobs")
    assert ids is not None and len(ids) == max_tokens, "Missing output token IDs"
    assert probabilities is not None and len(probabilities) == max_tokens, "Missing output logprobs"
    assert all(value is not None and math.isfinite(value) for value in probabilities)
    return dict(latency_ms=elapsed_ms, prompt_tokens=len(tokens),
                token_ids=ids, logprobs=probabilities, text=choice.get("text"),
                usage=usage, finish_reason=choice.get("finish_reason"))


def phase(name, command, work, prompts, order, report, port):
    if port_busy(port):
        raise RuntimeError(f"Port {port} is already in use; no existing process will be stopped")
    log = work / f"{name}_server.log"
    result = dict(command=command, warmup=[], requests=[])
    report["phases"][name] = result
    session = requests.Session()
    session.trust_env = False
    url = f"http://127.0.0.1:{port}"
    print(f"\n=== {name}: starting server ===", flush=True)
    with log.open("w", encoding="utf-8") as output:
        environment = os.environ.copy()
        environment["VLLM_LOGGING_LEVEL"] = "INFO"
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True,
                                   env=environment)
        try:
            started, next_message = time.monotonic(), time.monotonic() + 30
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"{name}: server exited with {process.returncode}")
                try:
                    if session.get(url + "/health", timeout=2).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                if time.monotonic() - started > 600:
                    raise TimeoutError(f"{name}: server startup exceeded 600 seconds")
                if time.monotonic() >= next_message:
                    print(f"{name}: waiting for startup ({time.monotonic() - started:.0f}s)", flush=True)
                    next_message += 30
                time.sleep(1)
            print(f"{name}: health 200; warmup begins", flush=True)
            for repeat in range(2):
                for length in LENGTHS:
                    result["warmup"].append(generate(session, url, prompts[str(length)], 1,
                                                       work, f"{name}_warm_{repeat}_{length}"))
            result["decode_smoke"] = generate(session, url, prompts["128"], 16, work, f"{name}_decode")
            print(f"{name}: warmup complete; timed requests begin", flush=True)
            for index, length in enumerate(order):
                row = generate(session, url, prompts[str(length)], 1, work, f"{name}_{index}")
                row["request_index"] = index
                result["requests"].append(row)
                (work / f"{name}_responses.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                if (index + 1) % len(LENGTHS) == 0:
                    print(f"{name}: {index + 1}/{len(order)} requests complete", flush=True)
        except BaseException:
            print(f"\n=== {name}: last server log lines ===", flush=True)
            output.flush()
            print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-45:]), flush=True)
            raise
        finally:
            stop_owned(process)
            session.close()
    text = log.read_text(encoding="utf-8", errors="replace")
    if "Using AttentionBackendEnum.TRITON_ATTN backend." not in text:
        raise RuntimeError(f"{name}: TRITON_ATTN backend selection not confirmed in log")
    result["activation_logs"] = [line for line in text.splitlines() if MARKER in line]
    if name == "B_warps2" and not result["activation_logs"]:
        raise RuntimeError("Candidate guard never activated; refusing to label this a warps=2 result")
    if name != "B_warps2" and result["activation_logs"]:
        raise RuntimeError("Baseline unexpectedly activated the candidate")
    for line in result["activation_logs"]:
        print(line, flush=True)
    deadline = time.monotonic() + 20
    while port_busy(port) and time.monotonic() < deadline:
        time.sleep(0.5)
    time.sleep(2)
    return result


def summarize(report):
    phases = report["phases"]
    expected = phases["A1_baseline"]
    max_logprob_error = 0.0
    for phase_name in ("B_warps2", "A2_restored"):
        actual = phases[phase_name]
        pairs = list(zip(expected["requests"], actual["requests"]))
        pairs.append((expected["decode_smoke"], actual["decode_smoke"]))
        assert len(expected["requests"]) == len(actual["requests"])
        for a, b in pairs:
            assert a["prompt_tokens"] == b["prompt_tokens"]
            assert a["token_ids"] == b["token_ids"], f"Output token mismatch in {phase_name}"
            for x, y in zip(a["logprobs"], b["logprobs"]):
                error = abs(x - y)
                max_logprob_error = max(max_logprob_error, error)
                assert error <= LOGPROB_ATOL, f"Selected logprob mismatch: {error}"
    report["output_check"] = dict(token_ids_match=True,
        max_selected_logprob_abs_error=max_logprob_error, atol=LOGPROB_ATOL,
        scope="one-token responses plus 16-token decode smoke; not full-vocabulary logits")
    print("\n=== E2E HTTP LATENCY SUMMARY (ms; one output token) ===", flush=True)
    rows = []
    for length in LENGTHS:
        values = {name: [r["latency_ms"] for r in result["requests"] if r["prompt_tokens"] == length]
                  for name, result in phases.items()}
        medians = {name: statistics.median(v) for name, v in values.items()}
        a1, b, a2 = (medians[name] for name in ("A1_baseline", "B_warps2", "A2_restored"))
        row = dict(prompt_tokens=length, samples_ms=values, medians_ms=medians,
                   speedup_vs_A1=a1 / b, speedup_vs_A2=a2 / b,
                   speedup_vs_mean_baseline_medians=((a1 + a2) / 2) / b,
                   baseline_drift_ratio=a2 / a1)
        rows.append(row)
        print(f"q={length:4d} A1={a1:.3f} B={b:.3f} A2={a2:.3f} "
              f"speedup={row['speedup_vs_mean_baseline_medians']:.3f}x "
              f"A2/A1={row['baseline_drift_ratio']:.3f}", flush=True)
    report["summary"] = rows
    report["baseline_drift_within_10_percent"] = all(abs(r["baseline_drift_ratio"] - 1) <= 0.1 for r in rows)
    print("output token/logprob check: PASS", report["output_check"], flush=True)
    print("baseline drift within predefined 10% band:", report["baseline_drift_within_10_percent"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    assert args.rounds >= 3, "Use at least 3 rounds"
    assert args.output_root.is_dir(), "Output root must already exist"
    if port_busy(args.port):
        raise RuntimeError(f"Port {args.port} is occupied; this script will not stop an existing service")
    assert version("vllm") == "0.32.0", "Expected vLLM 0.32.0"
    package = distribution("vllm")
    source = Path(package.locate_file("vllm/v1/attention/ops/triton_unified_attention.py"))
    original = source.read_bytes()
    saved = Path("/content/attention_baseline") / source.name
    if not saved.is_file() or saved.read_bytes() != original:
        raise RuntimeError("Installed source must match saved baseline; no source has been edited")
    changed = make_patch(original.decode("utf-8")).encode("utf-8")
    test_results = guard_self_test()
    stamp = datetime.now(timezone.utc).strftime("attention_e2e_aba_%Y%m%d_%H%M%S_%f_utc")
    work = Path(tempfile.mkdtemp(prefix="attention_e2e_"))
    destination = args.output_root / stamp
    shutil.copy2(__file__, work / Path(__file__).name)
    (work / "attention_original.py").write_bytes(original)
    (work / "attention_guarded_warps2.py").write_bytes(changed)
    report = dict(status="RUNNING", python=sys.version,
                  packages={name: version(name) for name in ("vllm", "torch", "triton", "transformers")},
                  model=MODEL, scope_guard_tests=test_results, phases={},
                  source_sha256=hashlib.sha256(original).hexdigest(),
                  candidate_sha256=hashlib.sha256(changed).hexdigest(),
                  metric="warm non-streaming single-output-token HTTP round trip, concurrency=1; not streaming TTFT",
                  rounds=args.rounds, output_logprob_atol=LOGPROB_ATOL)

    def on_signal(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}; restoring source")

    signal.signal(signal.SIGTERM, on_signal)
    try:
        print("scope guard self-test: PASS", test_results, flush=True)
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
        from huggingface_hub import HfApi
        from transformers import AutoTokenizer

        revision = HfApi().model_info(MODEL).sha
        assert revision, "Could not resolve model revision"
        report["model_revision"] = revision
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision, trust_remote_code=False)
        paragraph = "GPU inference uses parallel computation, memory paging, and careful numerical validation. "
        pool = tokenizer.encode(paragraph * 512, add_special_tokens=False)
        assert len(pool) >= max(LENGTHS)
        prompts = {str(length): pool[:length] for length in LENGTHS}
        rng = random.Random(20261030)
        order = []
        for _ in range(args.rounds):
            lengths = list(LENGTHS)
            rng.shuffle(lengths)
            order.extend(lengths)
        workload = dict(model=MODEL, revision=revision, prompt_token_ids=prompts,
                        measured_order=order, max_tokens=1, prefix_caching=False)
        workload_path = work / "workload.json"
        workload_path.write_text(json.dumps(workload, indent=2), encoding="utf-8")
        report["workload_sha256"] = hashlib.sha256(workload_path.read_bytes()).hexdigest()
        executable = Path(sys.executable).parent / "vllm"
        command = [str(executable), "serve", MODEL, "--revision", revision,
                   "--tokenizer-revision", revision, "--host", "127.0.0.1", "--port", str(args.port),
                   "--dtype", "half", "--max-model-len", "2048", "--max-num-seqs", "8",
                   "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", "0.8",
                   "--attention-backend", "TRITON_ATTN", "--block-size", "16",
                   "--no-enable-prefix-caching", "--generation-config", "vllm", "--seed", "0"]
        report["command"] = command
        for name, data in (("A1_baseline", original), ("B_warps2", changed), ("A2_restored", original)):
            # Only overwrite our two known source states, never an unrelated edit.
            if source.read_bytes() not in (original, changed):
                raise RuntimeError("Unexpected concurrent source change; refusing overwrite")
            source.write_bytes(data)
            phase(name, command, work, prompts, order, report, args.port)
            (work / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        summarize(report)
        report["status"] = "PASS"
    except BaseException:
        report["status"] = "FAIL"
        report["error"] = traceback.format_exc()
        raise
    finally:
        if source.read_bytes() in (original, changed):
            source.write_bytes(original)
        report["source_restored"] = source.read_bytes() == original
        if not report["source_restored"]:
            report["status"] = "FAIL"
        (work / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in work.iterdir() if p.is_file()}
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        shutil.copytree(work, destination)
        for name, expected in manifest.items():
            assert hashlib.sha256((destination / name).read_bytes()).hexdigest() == expected, name
        print("status:", report["status"], flush=True)
        print("source restored:", report["source_restored"], flush=True)
        print("saved:", destination, flush=True)
        print("backup SHA256 verification: PASS", flush=True)


if __name__ == "__main__":
    main()
