"""Audit the frozen boundary archive offline; never execute archived Python."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    digest = sha(args.archive.read_bytes())
    require(digest == "1a40f39200c59810a045374103782292d02ac72a5c19350ae7f5bec6f849a214", "Archive hash")
    rows, samples = [], []
    with zipfile.ZipFile(args.archive) as z:
        members = [e.filename for e in z.infolist() if not e.is_dir()]
        require(len(members) == len(set(members)), "Duplicate archive members")
        manifest = json.loads(z.read("archive_manifest.json"))["files"]
        require(set(members) == set(manifest) | {"archive_manifest.json"}, "Manifest member set")
        for name, expected in manifest.items():
            require(sha(z.read(name)) == expected, f"File hash: {name}")
        roots = {name.split("/")[0] for name in manifest}
        require(len(roots) == 1, "Run directory")
        root = roots.pop() + "/"

        def load(name):
            return json.loads(z.read(root + name))

        nested = load("manifest.json")
        for name, expected in nested.items():
            require(sha(z.read(root + name)) == expected, f"Nested hash: {name}")
        local = ["benchmarks/bench_attention_boundaries.py", "benchmarks/bench_attention_warps.py",
                 "benchmarks/probe_attention_policy.py", "kernels/attention_sm75_policy.py"]
        for name in local:
            require((repo / name).read_bytes() == z.read(root + Path(name).name), f"Tested script differs: {name}")
        report = load("report.json")
        require(report["schema"] == "attention_boundaries_v1" and report["status"] == "PASS", "Run status")
        require(report["installed_source_unchanged"] is True, "Installed source changed")
        for key, name in (("source_sha256", "attention_original.py"), ("candidate_sha256", "attention_clean_warps2.py")):
            require(sha(z.read(root + name)) == report[key], key)
        require(len(report["jobs"]) == len({r["name"] for r in report["jobs"]}) == 28, "Job count")
        worst = 0.0
        for job in report["jobs"]:
            expected_clean = 2 if len(job["spec"]) == 1 and 128 <= job["spec"][0][0] <= 2001 else 4
            timings = job["timings"]["variants"]
            require(len(job["timings"]["orders"]) == 7, "Timing round count")
            for order in job["timings"]["orders"]:
                require(sorted(order) == ["baseline", "clean", "forced2"], "Timing order")
            row = dict(name=job["name"], spec=job["spec"], page_size=job["page"], clean_warps=expected_clean)
            for name, expected in (("baseline", 4), ("clean", expected_clean), ("forced2", 2)):
                require(job["launches"][name]["num_warps"] == expected, "Observed launch")
                error = job["correctness"][name]["max_scaled_error"]
                require(math.isfinite(error) and 0 <= error <= 1, "Precision")
                worst = max(worst, error)
                t = timings[name]
                values = t["samples_us"]
                require(len(values) == 7 and all(math.isfinite(x) and x > 0 for x in values), "Latency samples")
                require(t["median_us"] == statistics.median(values) and t["min_us"] == min(values)
                        and t["max_us"] == max(values), "Saved timing statistics")
                ratio = statistics.median(a / b for a, b in zip(timings["baseline"]["samples_us"], values))
                require(ratio == t["paired_speedup_median"], "Saved paired ratio")
                row[name + "_median_us"] = t["median_us"]
                row[name + "_paired_speedup"] = ratio
                for i, value in enumerate(values):
                    samples.append(dict(job=job["name"], variant=name, round=i, gpu_us=value))
            rows.append(row)
        audit = dict(status="PASS", archive_sha256=digest, archive_bytes=args.archive.stat().st_size,
            files_verified=len(manifest), nested_hashes_verified=len(nested), local_scripts_verified=local,
            packages=report["packages"], gpu=report["gpu"], source_sha256=report["source_sha256"],
            candidate_sha256=report["candidate_sha256"], installed_source_unchanged=True,
            correctness_variant_cases=84, timing_samples=len(samples), max_scaled_error=worst, jobs=rows,
            metric=report["metric"], scope="synthetic isolated kernel; not serving or main-branch validation")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output_dir / "gpu_samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    print(json.dumps({k: v for k, v in audit.items() if k != "jobs"}, indent=2))
    for row in rows:
        print(f"{row['name']:28s} clean={row['clean_paired_speedup']:.3f}x forced2={row['forced2_paired_speedup']:.3f}x")


if __name__ == "__main__":
    main()
