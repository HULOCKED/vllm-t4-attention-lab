"""Verify and summarize the frozen Colab attention evidence ZIP using stdlib.

Archive members are read as data; archived Python/bytecode is never executed.
No GPU, model download, or archive extraction is needed.
"""

import argparse
from collections import Counter
import csv
import difflib
import gzip
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import statistics
import subprocess
import tempfile
import zipfile


PHASES = ("A1_baseline", "B_warps2", "A2_restored")
TARGET = "vllm/v1/attention/ops/triton_unified_attention.py"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def stats(values):
    require(values and all(math.isfinite(v) and v > 0 for v in values), "Invalid latency samples")
    return dict(n=len(values), min_ms=min(values), median_ms=statistics.median(values),
                p90_ms=percentile(values, 0.9), max_ms=max(values),
                sample_cv=statistics.stdev(values) / statistics.mean(values) if len(values) > 1 else None)


def log_audit(text, warmup_count, timed_count):
    completed = 0
    events, jit, errors = [], [], []
    for number, line in enumerate(text.splitlines(), 1):
        match = re.search(r'"POST /v1/completions HTTP/[^\"]+" (\d{3})', line)
        if match:
            completed += 1
            events.append(int(match.group(1)))
        region = ("warmup_or_decode_smoke" if completed < warmup_count else
                  "timed_requests" if completed < warmup_count + timed_count else
                  "after_last_response")
        event = dict(line=number, completed_requests=completed, region=region, text=line)
        if "JIT compilation during inference" in line:
            jit.append(event)
        if re.search(r"\bERROR\b|Traceback \(most recent call last\)", line):
            errors.append(event)
    return dict(completed_http_posts=completed, status_counts=dict(Counter(events)),
                jit_events=jit, error_events=errors,
                timed_jit_events=[e for e in jit if e["region"] == "timed_requests"],
                timed_error_events=[e for e in errors if e["region"] == "timed_requests"],
                region_method="server-log order relative to POST response counts; not absolute request timestamps")


def analyze(archive, repo):
    result = dict(archive_sha256=digest(archive.read_bytes()), archive_bytes=archive.stat().st_size)
    csv_rows = []
    with zipfile.ZipFile(archive) as z:
        members = [entry.filename for entry in z.infolist() if not entry.is_dir()]
        require(len(members) == len(set(members)), "Duplicate ZIP member names")
        manifest = json.loads(z.read("archive_manifest.json"))
        declared = manifest["files"]
        require(set(members) == set(declared) | {"archive_manifest.json"}, "ZIP/manifest member mismatch")
        for name, expected in declared.items():
            require(digest(z.read(name)) == expected, f"SHA256 mismatch: {name}")
        nested_count = 0
        for name in declared:
            if name.endswith("/manifest.json"):
                nested = json.loads(z.read(name))
                parent = str(PurePosixPath(name).parent)
                for filename, expected in nested.items():
                    require(digest(z.read(parent + "/" + filename)) == expected, filename)
                    nested_count += 1
        result.update(files_verified=len(declared), nested_hashes_verified=nested_count,
                      missing_optional=manifest.get("missing_optional", []))

        def run(prefix):
            matches = {name.split("/")[0] for name in declared if name.startswith(prefix)}
            require(len(matches) == 1, f"Expected one run for {prefix}: {matches}")
            return matches.pop()

        def read_json(name):
            return json.loads(z.read(name))

        baseline_dir = run("attention_baseline_")
        correctness_dir = run("attention_correctness_")
        sweep_dir = run("attention_warps_2026")
        extended_dir = run("attention_warps2_validation_")
        e2e_dir = run("attention_e2e_aba_")
        e2e = read_json(e2e_dir + "/report.json")
        original = z.read(e2e_dir + "/attention_original.py")
        candidate = z.read(e2e_dir + "/attention_guarded_warps2.py")
        require(digest(original) == e2e["source_sha256"], "Original source mismatch")
        require(digest(candidate) == e2e["candidate_sha256"], "Candidate source mismatch")
        require(z.read(baseline_dir + "/triton_unified_attention.py") == original, "Baseline snapshots differ")
        environment = read_json(baseline_dir + "/environment.json")
        for name, expected in environment["source_sha256"].items():
            require(digest(z.read(baseline_dir + "/" + name)) == expected, name)
        for directory, filename in ((correctness_dir, "triton_unified_attention.py"),
                                    (sweep_dir, "attention_baseline.py"),
                                    (extended_dir, "attention_baseline.py")):
            require(z.read(directory + "/" + filename) == original, f"Source drift: {directory}")
        correctness = read_json(correctness_dir + "/report.json")
        require(digest(z.read(correctness_dir + "/report.json")) ==
                z.read(correctness_dir + "/report.sha256").decode().split()[0], "Correctness report checksum")
        require(correctness["status"] == "PASS" and len(correctness["cases"]) == 8, "Correctness run incomplete")
        require(all(row["passed"] and row["max_scaled_error"] <= 1 for row in correctness["cases"]), "Numerical failure")
        sweep = read_json(sweep_dir + "/report.json")
        extended = read_json(extended_dir + "/report.json")
        require(sweep["status"] == extended["status"] == e2e["status"] == "PASS", "Experiment did not pass")
        require(sweep["installed_source_unchanged"] and extended["installed_source_unchanged"]
                and e2e["source_restored"], "Source preservation not confirmed")
        require(len(extended["jobs"]) == 23, "Extended run incomplete")
        for row in extended["jobs"]:
            require(set(row["correctness"]) == {"baseline", "warps_2"}, "Missing configuration")
            for check in row["correctness"].values():
                require(check["max_scaled_error"] <= 1, "Extended numerical failure")
        result["correctness"] = dict(baseline_cases=8, extended_cases=23,
            extended_max_abs=max(v["max_abs_error"] for row in extended["jobs"] for v in row["correctness"].values()))
        result["local_script_hashes_match"] = {}
        for directory, relative in ((correctness_dir, "scripts/check_unified_attention.py"),
                                    (sweep_dir, "benchmarks/bench_attention_warps.py"),
                                    (extended_dir, "benchmarks/validate_attention_warps2.py"),
                                    (e2e_dir, "benchmarks/bench_attention_e2e.py")):
            local = repo / relative
            matched = local.is_file() and local.read_bytes() == z.read(directory + "/" + local.name)
            result["local_script_hashes_match"][relative] = matched
        workload_bytes = z.read(e2e_dir + "/workload.json")
        require(digest(workload_bytes) == e2e["workload_sha256"], "Workload checksum mismatch")
        workload = json.loads(workload_bytes)
        require(workload["revision"] == e2e["model_revision"], "Model revisions differ")
        require(workload["prefix_caching"] is False and workload["max_tokens"] == 1, "Unexpected workload")
        result.update(model=e2e["model"], model_revision=e2e["model_revision"],
                      source_sha256=e2e["source_sha256"], candidate_sha256=e2e["candidate_sha256"],
                      workload_sha256=e2e["workload_sha256"], logs={}, http_statistics=[])
        order = workload["measured_order"]
        require(len(order) == e2e["rounds"] * len(workload["prompt_token_ids"]), "Request count mismatch")
        for phase_name in PHASES:
            phase = e2e["phases"][phase_name]
            require(phase["command"] == e2e["command"], "Server command differs between phases")
            raw = read_json(e2e_dir + "/" + phase_name + "_responses.json")
            for field in ("command", "warmup", "requests", "decode_smoke"):
                require(raw[field] == phase[field], f"Raw response/report mismatch: {phase_name}/{field}")
            require(len(phase["requests"]) == len(order), "Missing requests")
            require([row["prompt_tokens"] for row in phase["requests"]] == order, "Request order changed")
            for row in phase["warmup"] + phase["requests"] + [phase["decode_smoke"]]:
                require(row["usage"]["prompt_tokens"] == row["prompt_tokens"], "Prompt count mismatch")
                require(len(row["token_ids"]) == row["usage"]["completion_tokens"], "Output count mismatch")
                require((row["usage"].get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                        in (None, 0), "Unexpected prefix cache hit")
            text = z.read(e2e_dir + "/" + phase_name + "_server.log").decode()
            require("Using AttentionBackendEnum.TRITON_ATTN backend." in text, "Wrong backend")
            require("'enable_prefix_caching': False" in text or "enable_prefix_caching=False" in text, "Prefix caching not confirmed disabled")
            audit = log_audit(text, len(phase["warmup"]) + 1, len(order))
            require(audit["completed_http_posts"] == len(order) + len(phase["warmup"]) + 1, "Access-log count mismatch")
            require(all(int(status) == 200 for status in audit["status_counts"]), "HTTP error in access logs")
            lengths = sorted(set(int(m) for m in re.findall(r"T4_WARPS2_PREFILL_ACTIVE qlen=(\d+)", text)))
            require(lengths == sorted(set(order)) if phase_name == "B_warps2" else not lengths, "Activation scope mismatch")
            audit["activated_query_lengths"] = lengths
            result["logs"][phase_name] = audit
            for row in phase["requests"]:
                csv_rows.append(dict(phase=phase_name, request_index=row["request_index"],
                                     prompt_tokens=row["prompt_tokens"], latency_ms=row["latency_ms"]))
        maximum_error = 0.0
        reference = e2e["phases"][PHASES[0]]
        for phase_name in PHASES[1:]:
            actual = e2e["phases"][phase_name]
            for field in ("warmup", "requests", "decode_smoke"):
                pairs = [(reference[field], actual[field])] if field == "decode_smoke" else zip(reference[field], actual[field])
                for a, b in pairs:
                    require(a["token_ids"] == b["token_ids"], "Generated token mismatch")
                    require(len(a["logprobs"]) == len(b["logprobs"]), "Logprob count mismatch")
                    for x, y in zip(a["logprobs"], b["logprobs"]):
                        require(math.isfinite(x) and math.isfinite(y), "Nonfinite logprob")
                        maximum_error = max(maximum_error, abs(x - y))
        require(maximum_error <= e2e["output_logprob_atol"], "Logprob tolerance exceeded")
        result["output_check"] = dict(token_ids_match=True, max_selected_logprob_error=maximum_error,
                                      includes_warmup=True, includes_16_token_smoke=True)
        for expected in e2e["summary"]:
            length = expected["prompt_tokens"]
            samples = {p: [r["latency_ms"] for r in e2e["phases"][p]["requests"] if r["prompt_tokens"] == length] for p in PHASES}
            for phase_name in PHASES:
                require(samples[phase_name] == expected["samples_ms"][phase_name], "Summary sample mismatch")
                require(len(samples[phase_name]) == e2e["rounds"], "Per-length round count mismatch")
            summaries = {p: stats(values) for p, values in samples.items()}
            a1, b, a2 = (summaries[p]["median_ms"] for p in PHASES)
            ratio = ((a1 + a2) / 2) / b
            require(math.isclose(ratio, expected["speedup_vs_mean_baseline_medians"], rel_tol=1e-12), "Speedup mismatch")
            result["http_statistics"].append(dict(prompt_tokens=length, phases=summaries,
                speedup=ratio, latency_reduction_percent=(1 - 1 / ratio) * 100,
                baseline_drift_ratio=a2 / a1,
                all_B_samples_below_all_A_samples=max(samples["B_warps2"]) < min(samples["A1_baseline"] + samples["A2_restored"])))
        result["profiles"] = []
        for prefix, kernel_match in (("triton_attention_ab_", "kernel_unified_attention"),
                                     ("flex_attention_", "flex_attention")):
            traces = [name for name in declared if name.startswith(prefix) and name.endswith(".pt.trace.json.gz")]
            for trace_name in traces:
                trace = json.loads(gzip.decompress(z.read(trace_name)))
                kernels = [e for e in trace["traceEvents"] if e.get("cat") == "kernel" and e.get("ph") == "X"]
                matches = [e for e in kernels if kernel_match in e.get("name", "")]
                total = sum(e["dur"] for e in kernels)
                attention = sum(e["dur"] for e in matches)
                result["profiles"].append(dict(trace=trace_name, gpu_kernel_events=len(kernels),
                    attention_calls=len(matches), attention_ms=attention / 1000,
                    all_gpu_kernel_ms=total / 1000, attention_kernel_fraction=attention / total if total else None))
        patch = "diff --git a/" + TARGET + " b/" + TARGET + "\n" + "".join(difflib.unified_diff(
            original.decode().splitlines(keepends=True), candidate.decode().splitlines(keepends=True),
            fromfile="a/" + TARGET, tofile="b/" + TARGET))
    result["status"] = "PASS"
    return result, csv_rows, patch


def check_patch(archive, patch):
    """Apply/reverse against archived source in an isolated temporary tree."""
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.startswith("attention_e2e_aba_") and n.endswith("/attention_original.py"))
        original = z.read(name)
        candidate = z.read(str(PurePosixPath(name).parent) + "/attention_guarded_warps2.py")
    ast_source = candidate.decode("utf-8")
    import ast
    ast.parse(ast_source)
    with tempfile.TemporaryDirectory(prefix="attention_patch_check_") as directory:
        target = Path(directory) / TARGET
        target.parent.mkdir(parents=True)
        target.write_bytes(original)

        def git(*flags):
            subprocess.run(["git", "apply", *flags, str(patch.resolve())],
                           cwd=directory, check=True, capture_output=True, text=True)

        git("--check")
        git()
        require(target.read_bytes() == candidate, "Applied patch differs from tested candidate")
        git("--reverse", "--check")
        git("--reverse")
        require(target.read_bytes() == original, "Reverse patch did not restore original")
    return dict(apply_check=True, exact_tested_candidate=True, reverse_check=True,
                original_restored=True, candidate_syntax=True, gpu_test_run=False,
                patch_sha256=digest(patch.read_bytes()))


def markdown(report):
    lines = ["# Local attention evidence audit", "", f"- Archive SHA256: `{report['archive_sha256']}`",
        f"- Verified files: {report['files_verified']}; nested manifest checks: {report['nested_hashes_verified']}.",
        f"- Model revision: `{report['model_revision']}`.",
        f"- All local benchmark scripts match executed snapshots byte for byte: {all(report['local_script_hashes_match'].values())}.",
        "- Generated tokens and selected-token logprobs rechecked, including warmup and decode smoke.",
        "", "## HTTP samples", "",
        "Ranges below are min–max across 8 samples per phase. No samples were excluded.", "",
        "| Input | A1 median [range] ms | B median [range] ms | A2 median [range] ms | Speedup | B below every baseline sample? |",
        "|---:|---|---|---|---:|---|"]
    for row in report["http_statistics"]:
        cells = [f"{row['phases'][p]['median_ms']:.3f} [{row['phases'][p]['min_ms']:.3f}, {row['phases'][p]['max_ms']:.3f}]" for p in PHASES]
        lines.append(f"| {row['prompt_tokens']} | " + " | ".join(cells) + f" | {row['speedup']:.3f}x | {row['all_B_samples_below_all_A_samples']} |")
    lines += ["", "q128 distributions overlap; this short-input effect is not established as a stable gain.",
        "The sample ranges at q512/q964/q2001 are separated in this run; independent reruns are still needed.",
        "", "## Log audit", "",
        "JIT regions are inferred from access-log response order. The first 9 completions are 8 warmups and one decode smoke request.", ""]
    for phase, audit in report["logs"].items():
        lines.append(f"- {phase}: {audit['completed_http_posts']} successful POSTs; "
                     f"JIT warnings: {len(audit['jit_events'])}, in timed region: {len(audit['timed_jit_events'])}; "
                     f"ERROR/Traceback events in timed region: {len(audit['timed_error_events'])}.")
    lines += ["", "This ordering check is not a hardware-counter measurement or proof that every compiler event was logged.",
              "", "## Earlier profiler traces", "",
              "Only Chrome trace GPU events with category `kernel` are summed, avoiding CPU-wrapper double counting.", ""]
    for profile in report["profiles"]:
        lines.append(f"- {profile['trace']}: {profile['attention_calls']} attention calls, "
                     f"{profile['attention_ms']:.3f} ms attention / {profile['all_gpu_kernel_ms']:.3f} ms all GPU kernels.")
    if "patch_check" in report:
        lines += ["", "## Tested experimental patch", "",
                  "The diff passes git apply --check, reproduces the exact tested candidate, and reverses to the original source in an isolated tree. Candidate syntax passes. No new GPU test was run."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--patch-output", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    report, rows, patch = analyze(args.archive, repo)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "evidence.zip"
    if destination.exists():
        require(digest(destination.read_bytes()) == report["archive_sha256"], "Existing canonical archive differs")
    elif args.archive.resolve() != destination.resolve():
        shutil.copy2(args.archive, destination)
    require(digest(destination.read_bytes()) == report["archive_sha256"], "Archive copy mismatch")
    if args.patch_output:
        args.patch_output.parent.mkdir(parents=True, exist_ok=True)
        args.patch_output.write_text(patch, encoding="utf-8")
        report["patch_check"] = check_patch(args.archive, args.patch_output)
    (args.output_dir / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (args.output_dir / "audit.md").write_text(markdown(report), encoding="utf-8")
    with (args.output_dir / "http_samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("phase", "request_index", "prompt_tokens", "latency_ms"))
        writer.writeheader()
        writer.writerows(rows)
    print(markdown(report))
    print("Archive import and audit: PASS")


if __name__ == "__main__":
    main()
