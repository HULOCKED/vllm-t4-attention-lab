"""A/B/A on the exact official wheel of a pinned upstream commit.

Independent environment, frozen model and inputs. Only owned servers are
stopped; the exact original Attention source is restored after the run.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distribution, distributions, version
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback
import zipfile

import torch
import bench_attention_e2e as base
import bench_attention_e2e_clean as clean

COMMIT = "be09292f0904ae594c5eeca401a926baefb90be5"
ORIGINAL_SHA = "c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da"
CANDIDATE_SHA = "328d266e634f5ab86a9f38ade365b6b6f8e8f43287b9fe0563405dbe9426e2ce"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not args.output_root.is_dir() or base.port_busy(args.port):
        raise RuntimeError("Need existing output root and unused port")
    if "be09292f0" not in version("vllm") or torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("Exact upstream wheel and SM75 are required")
    source = Path(distribution("vllm").locate_file("vllm/v1/attention/ops/triton_unified_attention.py"))
    original = source.read_bytes()
    if sha(original) != ORIGINAL_SHA:
        raise RuntimeError("Upstream source hash mismatch; refusing edit")
    anchor = "    launch_num_stages: int | None = None"
    if original.decode().count(anchor) != 1:
        raise RuntimeError("Unexpected launch-policy anchor")
    candidate = original.decode().replace(anchor, anchor + "\n" + clean.policy.POLICY_PATCH, 1).encode()
    if sha(candidate) != CANDIDATE_SHA:
        raise RuntimeError("Candidate differs from the isolated-file test")
    if clean.policy.guard_ast(candidate.decode()) != clean.policy.guard_ast("def guard():\n" + base.PATCH):
        raise RuntimeError("Scope guard changed")
    stamp = datetime.now(timezone.utc).strftime("attention_upstream_e2e_%Y%m%d_%H%M%S_%f_utc")
    work = Path(tempfile.mkdtemp(prefix="attention_upstream_e2e_"))
    destination = args.output_root / stamp
    destination.mkdir()
    parent = Path(__file__).resolve().parent
    for name in (Path(__file__).name, "bench_attention_e2e.py", "bench_attention_e2e_clean.py",
                 "probe_attention_policy.py", "bench_attention_warps.py"):
        shutil.copy2(parent / name, work / name)
    shutil.copy2(Path(clean.policy.__file__), work / "attention_sm75_policy.py")
    (work / "attention_original.py").write_bytes(original)
    (work / "attention_clean_warps2.py").write_bytes(candidate)
    provenance = distribution("vllm").read_text("direct_url.json")
    if not provenance:
        raise RuntimeError("Wheel provenance missing")
    provenance = json.loads(provenance)
    if f"wheels.vllm.ai/{COMMIT}/" not in provenance.get("url", ""):
        raise RuntimeError("Unexpected wheel provenance")
    report = dict(status="RUNNING", schema="upstream_e2e_v1", upstream_commit=COMMIT,
        upstream_install="exact official commit wheel with resolved dependencies", wheel_provenance=provenance,
        model=base.MODEL, model_revision=clean.REVISION, source_sha256=ORIGINAL_SHA,
        candidate_sha256=CANDIDATE_SHA, packages={n: version(n) for n in ("vllm", "torch", "triton", "transformers")},
        scope_guard_tests=base.guard_self_test(), guard_ast_matches_first_candidate=True,
        phases={}, rounds_per_case=4, metric="warm single-output-token non-streaming HTTP round trip, concurrency=1",
        samples_per_length_per_phase=12, output_logprob_atol=base.LOGPROB_ATOL, independent_session=False)
    (work / "dependency_versions.json").write_text(json.dumps(sorted((d.metadata["Name"], d.version)
        for d in distributions() if d.metadata["Name"]), indent=2), encoding="utf-8")

    def stop(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}; restore source")

    signal.signal(signal.SIGTERM, stop)
    try:
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi"], text=True)
        source.write_bytes(candidate)
        try:
            subprocess.run([sys.executable, "-u", str(parent / "probe_attention_policy.py"),
                "--expected-sha256", CANDIDATE_SHA, "--output", str(work / "preflight.json")], check=True)
        finally:
            if source.read_bytes() not in (original, candidate):
                raise RuntimeError("Unexpected external source edit")
            source.write_bytes(original)
        report["preflight"] = json.loads((work / "preflight.json").read_text())
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(base.MODEL, revision=clean.REVISION, trust_remote_code=False)
        data = clean.workload(tokenizer, 4)
        (work / "workload.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        report["workload_sha256"] = sha((work / "workload.json").read_bytes())
        executable = Path(sys.executable).parent / "vllm"
        command = [str(executable), "serve", base.MODEL, "--revision", clean.REVISION,
                   "--tokenizer-revision", clean.REVISION, "--host", "127.0.0.1", "--port", str(args.port),
                   "--dtype", "half", "--max-model-len", "2048", "--max-num-seqs", "8",
                   "--max-num-batched-tokens", "2048", "--gpu-memory-utilization", "0.8",
                   "--attention-backend", "TRITON_ATTN", "--block-size", "16",
                   "--no-enable-prefix-caching", "--generation-config", "vllm", "--seed", "0"]
        report["base_command"] = command
        for name, selected in (("A1_baseline", original), ("B_warps2", candidate), ("A2_restored", original)):
            if source.read_bytes() not in (original, candidate):
                raise RuntimeError("Unexpected concurrent source edit")
            source.write_bytes(selected)
            clean.run_phase(name, command, work, data, report, args.port)
            (destination / "checkpoint.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        clean.summarize(report, data)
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
        manifest = {str(p.relative_to(work)): sha(p.read_bytes()) for p in paths}
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        shutil.copytree(work, destination, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        for name, expected in manifest.items():
            if sha((destination / name).read_bytes()) != expected:
                raise RuntimeError("Backup mismatch: " + name)
        exports = args.output_root / "exports"
        exports.mkdir(exist_ok=True)
        exported = exports / (stamp + ".zip")
        members = {stamp + "/" + name: expected for name, expected in manifest.items()}
        members[stamp + "/manifest.json"] = sha((work / "manifest.json").read_bytes())
        with zipfile.ZipFile(exported, "w", zipfile.ZIP_DEFLATED) as z:
            for name in members:
                z.write(work / str(Path(name).relative_to(stamp)), name)
            z.writestr("archive_manifest.json", json.dumps(dict(files=members), indent=2))
        with zipfile.ZipFile(exported) as z:
            assert all(sha(z.read(n)) == h for n, h in members.items())
        print("status:", report["status"], flush=True)
        print("source restored:", report["source_restored"], flush=True)
        print("export_zip:", exported, flush=True)
        print("export_zip_sha256:", sha(exported.read_bytes()), flush=True)
        print("backup SHA256 verification: PASS", flush=True)


if __name__ == "__main__":
    main()
