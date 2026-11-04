"""Audit exact-commit wheel kernel evidence and cross-check serving identity."""

import argparse
import csv
import json
from pathlib import Path
import zipfile

from analyze_attention_upstream_file_evidence import analyze, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--serving-audit", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    audit, samples = analyze(args.archive, args.expected_sha256, repo,
        schema="upstream_attention_kernel_v1",
        installed_sha="c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da",
        entry="benchmarks/bench_attention_upstream_kernel.py")
    serving = json.loads(args.serving_audit.read_text(encoding="utf-8"))
    require(serving["status"] == "PASS", "Serving evidence audit failed")
    with zipfile.ZipFile(args.archive) as z:
        root = next(n.rsplit("/",1)[0] for n in z.namelist() if n.endswith("/report.json"))
        report = json.loads(z.read(root + "/report.json"))
        require(all(audit["packages"][k] == serving["packages"][k] for k in audit["packages"]), "Serving package identities differ")
        require(report["wheel_provenance"] == serving["wheel_provenance"], "Serving wheel identity differs")
        require(json.loads(z.read(root + "/dependency_versions.json")) == serving["environment"]["dependency_versions"], "Serving dependencies differ")
        audit["wheel_provenance"] = report["wheel_provenance"]
        audit["serving_archive_sha256"] = serving["archive_sha256"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/"audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (args.output_dir/"gpu_samples.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    print(json.dumps({k:v for k,v in audit.items() if k != "jobs"},indent=2))
    for row in audit["jobs"]:
        print(f"{row['name']:28s} {row['baseline_median_us']:.3f} -> {row['clean_median_us']:.3f} us {row['clean_paired_speedup']:.3f}x")


if __name__ == "__main__":
    main()
