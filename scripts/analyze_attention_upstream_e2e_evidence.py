"""Offline audit of exact-commit wheel provenance and full serving A/B/A."""

import argparse
import csv
import json
from pathlib import Path
import zipfile

from analyze_attention_clean_evidence import analyze
from analyze_attention_evidence import digest, require

COMMIT = "be09292f0904ae594c5eeca401a926baefb90be5"
ENV_SHA = "6319f448365469d7f6a1c39afd4250263c3b97bc6b3bd03f83f9982e0f0c76ff"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--environment-archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    require(digest(args.environment_archive.read_bytes()) == ENV_SHA, "Environment archive identity")
    with zipfile.ZipFile(args.environment_archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        for name, sha in manifest.items():
            require(digest(z.read(name)) == sha, "Environment evidence hash: " + name)
        environment = json.loads(z.read("environment.json"))
        environment_report = json.loads(z.read("report.json"))
        require(environment_report["status"] == "PASS", "Environment installation failed")
    repo = Path(__file__).resolve().parents[1]
    audit, rows = analyze(args.archive, repo, expected_archive=args.expected_sha256,
                          schema="upstream_e2e_v1",
                          extra_local_paths=("benchmarks/bench_attention_upstream_e2e.py",))
    with zipfile.ZipFile(args.archive) as z:
        name = next(n for n in z.namelist() if n.endswith("/report.json"))
        report = json.loads(z.read(name))
        require(report["upstream_commit"] == COMMIT, "Wrong upstream commit")
        require(report["scope_guard_tests"] == {"accepted": 1, "rejected": 28}
                and report["guard_ast_matches_first_candidate"] is True, "CPU scope guard checks")
        require(report["model_revision"] == "7ae557604adf67be50417f59c2c2f167def9a775", "Model revision")
        require(report["source_sha256"] == "c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da", "Upstream source")
        require(report["candidate_sha256"] == "328d266e634f5ab86a9f38ade365b6b6f8e8f43287b9fe0563405dbe9426e2ce", "Exact candidate")
        require(report["packages"] == {"vllm": "0.33.0rc1.dev477+gbe09292f0", "torch": "2.14.0+cu130",
                                       "triton": "3.8.0", "transformers": "5.22.1"}, "Resolved package identities")
        require(f"https://wheels.vllm.ai/{COMMIT}/" in report["wheel_provenance"]["url"], "Official wheel URL")
        require(report["wheel_provenance"] == environment["direct_url"], "Installed wheel provenance changed")
        require(environment["status"] == "PASS" and environment["source_sha256"] == report["source_sha256"], "Installation probe")
        require(all(environment[n] == report["packages"][n] for n in ("vllm", "torch", "triton")), "Installation package versions")
        dependencies = json.loads(z.read(name.rsplit("/", 1)[0] + "/dependency_versions.json"))
        require(len(dependencies) >= 190 and dependencies == environment["dependency_versions"], "Dependency set changed")
        root = name.rsplit("/", 1)[0]
        for phase_name, phase in audit["phases"].items():
            lines = z.read(root + "/" + phase_name + "_server.log").decode().splitlines()
            shutdown = next(i for i, line in enumerate(lines, 1) if "[shutdown]" in line)
            errors = phase["log_audit"]["error_events"]
            require(all(e["line"] > shutdown and e["completed_requests"] == 74
                        and e["region"] == "after_last_response" for e in errors), "Error before owned shutdown")
            phase["shutdown_context"] = dict(first_shutdown_line=shutdown, error_lines=len(errors),
                all_errors_after_shutdown_and_last_response=True,
                note="B and restored A2 log EngineDeadError during SIGTERM abort teardown; retained, not counted as request failures")
        audit.update(upstream_commit=COMMIT, wheel_provenance=report["wheel_provenance"],
                     environment_archive_sha256=ENV_SHA, environment_report=environment_report,
                     environment=environment, dependency_count=len(dependencies))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output_dir / "http_latency.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(status=audit["status"], verified_files=audit["files_verified"],
                         timed_requests=len(rows), output_check=audit["output_check"],
                         summary=audit["summary"]), indent=2))


if __name__ == "__main__":
    main()
