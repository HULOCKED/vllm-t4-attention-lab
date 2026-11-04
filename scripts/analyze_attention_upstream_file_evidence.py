"""Offline audit of pinned upstream-file GPU evidence; no archived code runs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile


def sha(b):
    return hashlib.sha256(b).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def analyze(archive, expected_archive, repo, *, schema="upstream_attention_file_v1",
            installed_sha="a1d13e015969ce0b80a1024ba9e9703bfa50481cd9aa7d8f893f6cc955e657a1",
            entry="benchmarks/bench_attention_upstream_file.py"):
    digest = sha(archive.read_bytes())
    require(digest == expected_archive, "Archive hash")
    summaries, samples = [], []
    with zipfile.ZipFile(archive) as z:
        members = [e.filename for e in z.infolist() if not e.is_dir()]
        manifest = json.loads(z.read("archive_manifest.json"))["files"]
        require(len(members) == len(set(members)) and set(members) == set(manifest) | {"archive_manifest.json"}, "ZIP members")
        for name, expected in manifest.items():
            require(sha(z.read(name)) == expected, "Hash: " + name)
        roots = {name.split("/")[0] for name in manifest}
        require(len(roots) == 1, "Run root")
        root = roots.pop() + "/"
        report = json.loads(z.read(root + "report.json"))
        nested = json.loads(z.read(root + "manifest.json"))
        for name, expected in nested.items():
            require(sha(z.read(root + name)) == expected, "Nested hash: " + name)
        require(report["status"] == "PASS" and report["schema"] == schema, "Run status")
        require(report["installed_source_unchanged"], "Installed source changed")
        require(report["upstream_commit"] == "be09292f0904ae594c5eeca401a926baefb90be5", "Commit")
        sources = {"upstream_attention.py": ("upstream_source_sha256", "c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da"),
                   "upstream_attention_warps2.py": ("candidate_sha256", "328d266e634f5ab86a9f38ade365b6b6f8e8f43287b9fe0563405dbe9426e2ce"),
                   "installed_attention.py": ("installed_source_sha256", installed_sha)}
        for name, (field, expected) in sources.items():
            require(sha(z.read(root + name)) == report[field] == expected, "Source provenance")
        scripts = [entry, "benchmarks/bench_attention_boundaries.py",
                   "benchmarks/bench_attention_warps.py", "benchmarks/probe_attention_policy.py", "kernels/attention_sm75_policy.py"]
        for name in scripts:
            require((repo / name).read_bytes() == z.read(root + Path(name).name), "Tested script: " + name)
        require(len(report["jobs"]) == len({j["name"] for j in report["jobs"]}) == 28, "Job count")
        worst = 0
        for job in report["jobs"]:
            expected = 2 if len(job["spec"]) == 1 and 128 <= job["spec"][0][0] <= 2001 else 4
            row = dict(name=job["name"], spec=job["spec"], page=job["page"], clean_warps=expected)
            orders = job["timings"]["orders"]
            require(len(orders) == 7 and all(sorted(o) == ["baseline", "clean"] for o in orders), "Timing orders")
            timings = job["timings"]["variants"]
            for name in ("baseline", "clean"):
                error = job["correctness"][name]["max_scaled_error"]
                require(math.isfinite(error) and 0 <= error <= 1, "Precision")
                worst = max(worst, error)
                require(job["launches"][name]["num_warps"] == (expected if name == "clean" else 4), "Launch policy")
                t = timings[name]
                values = t["samples_us"]
                require(len(values) == 7 and all(math.isfinite(x) and x > 0 for x in values), "Samples")
                require(t["median_us"] == statistics.median(values) and t["min_us"] == min(values) and t["max_us"] == max(values), "Statistics")
                ratio = statistics.median(a / b for a, b in zip(timings["baseline"]["samples_us"], values))
                require(t["paired_speedup_median"] == ratio, "Paired speedup")
                row[name + "_median_us"] = t["median_us"]
                row[name + "_paired_speedup"] = ratio
                samples.extend(dict(job=job["name"], variant=name, round=i, gpu_us=x) for i, x in enumerate(values))
            summaries.append(row)
        audit = dict(status="PASS", archive_sha256=digest, archive_bytes=archive.stat().st_size,
            files_verified=len(manifest), nested_hashes_verified=len(nested), local_scripts_verified=scripts,
            upstream_commit=report["upstream_commit"], scope=report["scope"], packages=report["packages"],
            installed_source_unchanged=True, correctness_variant_cases=56, timing_samples=len(samples),
            max_scaled_error=worst, dependency_entries=len(json.loads(z.read(root + "dependency_versions.json"))), jobs=summaries)
    return audit, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    audit, samples = analyze(args.archive, args.expected_sha256, Path(__file__).resolve().parents[1])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output_dir / "gpu_samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    print(json.dumps({k: v for k, v in audit.items() if k != "jobs"}, indent=2))
    for row in audit["jobs"]:
        print(f"{row['name']:28s} {row['baseline_median_us']:.3f} -> {row['clean_median_us']:.3f} us {row['clean_paired_speedup']:.3f}x")


if __name__ == "__main__":
    main()
