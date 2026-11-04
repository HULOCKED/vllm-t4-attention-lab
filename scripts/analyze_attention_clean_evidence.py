"""Offline audit of the frozen clean_repeat_v1 ZIP; archived code is never executed."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import statistics
import zipfile

from analyze_attention_evidence import PHASES, digest, log_audit, require, stats


EXPECTED_ARCHIVE = "7b1786c325e68974cf5a0fc63802284b547a37ce538f0260ec15e7c9af593f5b"


def analyze(archive, repo, *, expected_archive=EXPECTED_ARCHIVE,
            schema="clean_repeat_v1", extra_local_paths=()):
    require(digest(archive.read_bytes()) == expected_archive, "Unexpected frozen archive")
    audit = dict(archive_sha256=expected_archive, archive_bytes=archive.stat().st_size)
    csv_rows = []
    with zipfile.ZipFile(archive) as z:
        names = [e.filename for e in z.infolist() if not e.is_dir()]
        require(len(names) == len(set(names)), "Duplicate ZIP members")
        declared = json.loads(z.read("archive_manifest.json"))["files"]
        require(set(names) == set(declared) | {"archive_manifest.json"}, "Manifest members differ")
        for name, sha in declared.items():
            require(digest(z.read(name)) == sha, f"Archive hash: {name}")
        roots = {name.split("/")[0] for name in declared}
        require(len(roots) == 1, "Expected one run directory")
        root = roots.pop()

        def read(name):
            return z.read(root + "/" + name)

        def load(name):
            return json.loads(read(name))

        nested = load("manifest.json")
        for name, sha in nested.items():
            require(digest(read(name)) == sha, f"Nested hash: {name}")
        report, workload, preflight = load("report.json"), load("workload.json"), load("preflight.json")
        require(report["schema"] == schema and report["status"] == "PASS", "Run failed")
        require(report["source_restored"] is True, "Source restoration not confirmed")
        require(report["preflight"] == preflight and preflight["status"] == "PASS", "Preflight differs")
        require(len(preflight["cases"]) == 8, "Preflight case count")
        for case in preflight["cases"]:
            require(case["launch"]["num_warps"] == case["expected_warps"], "Preflight launch")
            require(0 <= case["correctness"]["max_scaled_error"] <= 1, "Preflight precision")
        require(digest(read("attention_original.py")) == report["source_sha256"], "Original source")
        require(digest(read("attention_clean_warps2.py")) == report["candidate_sha256"], "Candidate source")
        require(digest(read("workload.json")) == report["workload_sha256"], "Workload hash")
        local_paths = ["benchmarks/bench_attention_e2e.py", "benchmarks/bench_attention_e2e_clean.py",
                       "benchmarks/bench_attention_warps.py", "benchmarks/probe_attention_policy.py",
                       "kernels/attention_sm75_policy.py"]
        local_paths.extend(extra_local_paths)
        for name in local_paths:
            require((repo / name).read_bytes() == read(Path(name).name), f"Local tested script differs: {name}")
        cases, order = workload["cases"], workload["measured_order"]
        require(len(cases) == 12 and len(order) == 48, "Workload case/sample count")
        for case_id, case in cases.items():
            require(len(case["token_ids"]) == case["prompt_tokens"], f"Input length: {case_id}")
            require(order.count(case_id) == 4, f"Case repeats: {case_id}")
        audit.update(files_verified=len(declared), nested_hashes_verified=len(nested),
                     local_tested_scripts_verified=local_paths, source_sha256=report["source_sha256"],
                     candidate_sha256=report["candidate_sha256"], packages=report["packages"],
                     model=report["model"], model_revision=report["model_revision"],
                     preflight=preflight, source_restored=True,
                     independent_session_flag=report["independent_session"], phases={})
        phases = report["phases"]
        for phase_name in PHASES:
            phase = phases[phase_name]
            require(phase == load(phase_name + "_responses.json"), "Responses/report mismatch")
            require([r["case_id"] for r in phase["requests"]] == order, "Request order differs")
            require(len(phase["warmup"]) == 24 and phase["untimed_completion_count"] == 26, "Warmup counts")
            require(phase["launch_proof"]["profiler_stopped_before_timing"] is True, "Profiler active")
            for row in phase["requests"]:
                require(row["prompt_tokens"] == cases[row["case_id"]]["prompt_tokens"], "Observed input length")
                require(row["usage"]["completion_tokens"] == 1 and len(row["token_ids"]) == 1, "Output length")
                require(math.isfinite(row["latency_ms"]) and row["latency_ms"] > 0, "Invalid latency")
                csv_rows.append(dict(phase=phase_name, **{k: row[k] for k in
                    ("request_index", "case_id", "style", "prompt_tokens", "latency_ms", "started_utc", "finished_utc")}))
            trace = json.loads(gzip.decompress(read(phase["launch_proof"]["trace"])))
            events = [e for e in trace["traceEvents"] if e.get("cat") == "kernel" and e.get("ph") == "X"
                      and "kernel_unified_attention" in e.get("name", "")]
            threads = 64 if phase_name == "B_warps2" else 128
            require(len(events) == 24, "Attention call count")
            resources = []
            for event in events:
                a = event["args"]
                require(math.prod(a["block"]) == threads, "Actual attention launch differs")
                resources.append(dict(block=a["block"], registers_per_thread=a.get("registers per thread"),
                    shared_bytes=a.get("shared memory"), static_occupancy=a.get("occupancy"),
                    estimated_occupancy_percent=a.get("est. achieved occupancy %")))
            require(resources == phase["launch_proof"]["attention_resources"], "Trace/report resource mismatch")
            log = read(phase_name + "_server.log").decode("utf-8", errors="replace")
            require("Using AttentionBackendEnum.TRITON_ATTN backend." in log, "Backend unconfirmed")
            require("T4_WARPS2_PREFILL_ACTIVE" not in log, "Old instrumented candidate")
            logs = log_audit(log, 26, 48)
            require(logs["completed_http_posts"] == 74 and logs["status_counts"] == {200: 74}, "HTTP log counts")
            require(not logs["timed_jit_events"] and not logs["timed_error_events"], "Timed-region JIT/error")
            audit["phases"][phase_name] = dict(timed_samples=48, attention_calls=24,
                attention_resources=resources[0], log_audit=logs)
        maximum = 0.0
        reference = phases[PHASES[0]]
        for phase_name in PHASES[1:]:
            actual = phases[phase_name]
            pairs = list(zip(reference["warmup"], actual["warmup"])) + list(zip(reference["requests"], actual["requests"]))
            pairs.extend([(reference["decode_smoke"], actual["decode_smoke"]),
                          (reference["launch_proof"]["output"], actual["launch_proof"]["output"])])
            for a, b in pairs:
                require(a["token_ids"] == b["token_ids"], "Generated token mismatch")
                require(len(a["logprobs"]) == len(b["logprobs"]) == len(a["token_ids"]), "Logprob count")
                maximum = max(maximum, *(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"])))
        require(maximum <= report["output_logprob_atol"], "Selected logprob error")
        require(maximum == report["output_check"]["max_selected_logprob_abs_error"], "Output summary differs")
        audit["output_check"] = dict(token_ids_match=True, max_selected_logprob_abs_error=maximum,
                                      includes_warmup_profile_and_decode_smoke=True, full_vocabulary_checked=False)
        audit["summary"] = []
        for saved in report["summary"]:
            length = saved["prompt_tokens"]
            samples = {name: [r["latency_ms"] for r in phases[name]["requests"] if r["prompt_tokens"] == length] for name in PHASES}
            require(samples == saved["samples_ms"], "Saved samples differ")
            medians = {name: statistics.median(values) for name, values in samples.items()}
            require(medians == saved["medians_ms"], "Saved medians differ")
            baseline = (medians[PHASES[0]] + medians[PHASES[2]]) / 2
            speedup = baseline / medians[PHASES[1]]
            require(speedup == saved["speedup_vs_mean_baseline_medians"], "Saved speedup differs")
            audit["summary"].append(dict(prompt_tokens=length, statistics={n: stats(s) for n, s in samples.items()},
                medians_ms=medians, baseline_ms=baseline, speedup=speedup,
                latency_reduction_percent=100 * (1 - 1 / speedup),
                baseline_drift_ratio=medians[PHASES[2]] / medians[PHASES[0]]))
        audit["by_case_summary"] = []
        for saved in report["by_case_summary"]:
            case_id = saved["case_id"]
            medians = {n: statistics.median(r["latency_ms"] for r in phases[n]["requests"] if r["case_id"] == case_id) for n in PHASES}
            speedup = ((medians[PHASES[0]] + medians[PHASES[2]]) / 2) / medians[PHASES[1]]
            require(medians == saved["medians_ms"] and speedup == saved["speedup"], "Per-case summary differs")
            audit["by_case_summary"].append(saved)
    audit["status"] = "PASS"
    return audit, csv_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    audit, rows = analyze(args.archive, Path(__file__).resolve().parents[1])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output_dir / "http_latency.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(status=audit["status"], files_verified=audit["files_verified"],
                         timed_samples=len(rows), summary=audit["summary"]), indent=2))


if __name__ == "__main__":
    main()
