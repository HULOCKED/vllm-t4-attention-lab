"""Bounded CUDA FA2 paged-Attention comparison on the same T4 tensors.

This does not change vLLM backend selection or installed source. Planning and
JIT compilation are excluded from the isolated-kernel graph measurements.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distribution, distributions, version
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    assert args.output_root.is_dir()
    stamp = datetime.now(timezone.utc).strftime("attention_flashinfer_boundaries_%Y%m%d_%H%M%S_%f_utc")
    work = Path(tempfile.mkdtemp(prefix="attention_flashinfer_boundaries_"))
    report = dict(status="RUNNING", scope="isolated kernel only; no serving backend change", jobs=[])
    parent = Path(__file__).resolve().parent
    for name in (Path(__file__).name, "bench_attention_boundaries.py", "bench_attention_warps.py",
                 "probe_attention_policy.py", "upstream_attention_warps2.py"):
        shutil.copy2(parent / name, work / name)
    source = None
    original = None
    try:
        report["packages"] = {n: version(n) for n in ("vllm", "torch", "triton", "flashinfer-python", "nvidia-cuda-nvcc")}
        report["dependency_versions"] = sorted((d.metadata["Name"],d.version) for d in distributions() if d.metadata["Name"])
        nvcc_dist = distribution("nvidia-cuda-nvcc")
        nvccs = [Path(nvcc_dist.locate_file(f)) for f in nvcc_dist.files or [] if f.name == "nvcc"]
        report["nvcc_candidates"] = [str(p) for p in nvccs]
        assert len(nvccs) == 1, "Could not locate the installed NVIDIA nvcc binary"
        sdk = Path('/content/cuda_toolchain_130/nvidia/cu13')
        cuda_home = sdk if (sdk/'bin/nvcc').is_file() else nvccs[0].parent.parent
        os.environ["CUDA_HOME"] = str(cuda_home)
        os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + str(cuda_home / "bin") + os.pathsep + os.environ["PATH"]
        os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"
        os.environ["MAX_JOBS"] = "2"
        report["cuda_home"] = str(cuda_home)
        report["ninja"] = shutil.which("ninja")
        report["nvcc_version"] = subprocess.check_output([str(cuda_home/'bin/nvcc'), "--version"],text=True)
        if cuda_home == sdk:
            shutil.copy2(sdk.parents[1]/'toolchain_report.json',work/'toolchain_report.json')
        print("CUDA_TOOLCHAIN",json.dumps({k:report[k] for k in ("packages","cuda_home","ninja","nvcc_version")}),flush=True)
        assert report["ninja"] and (cuda_home / "include/cuda_runtime.h").is_file(), "CUDA headers or Ninja missing"
        import torch
        import flashinfer
        import bench_attention_boundaries as study
        import bench_attention_warps as base
        assert torch.cuda.get_device_capability() == (7,5)
        assert version("vllm") == "0.33.0rc1.dev477+gbe09292f0" and version("triton") == "3.8.0"
        source = Path(base.original.__file__)
        original = source.read_bytes()
        assert sha(original) == "c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da"
        candidate = (parent/"upstream_attention_warps2.py").read_bytes()
        assert sha(candidate) == "328d266e634f5ab86a9f38ade365b6b6f8e8f43287b9fe0563405dbe9426e2ce"
        report.update(gpu=torch.cuda.get_device_name(), original_sha256=sha(original),candidate_sha256=sha(candidate))
        (work/"attention_original.py").write_bytes(original)
        clean = study.load_candidate(candidate,work)
        workspace = torch.empty(128*1024*1024,dtype=torch.uint8,device="cuda")
        torch.backends.cuda.matmul.allow_tf32 = False
        rng = random.Random(20261103)
        with torch.inference_mode():
            for index, job in enumerate(study.jobs()):
                q = job["spec"][0][0]
                base.BLOCK = job["page"]
                kwargs, reference = base.fixture(job["spec"],20261104+index)
                counts = [(n+p+base.BLOCK-1)//base.BLOCK for n,p in job["spec"]]
                starts = [0]
                for count in counts:
                    starts.append(starts[-1]+count)
                indices = torch.cat([kwargs["block_table"][i,:count] for i,count in enumerate(counts)])
                last_pages = [(n+p-1)%base.BLOCK+1 for n,p in job["spec"]]
                wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace,kv_layout="NHD",backend="fa2")
                print("FLASHINFER_PLAN_BEGIN",q,flush=True)
                wrapper.plan(qo_indptr=kwargs["cu_seqlens_q"],
                    paged_kv_indptr=torch.tensor(starts,dtype=torch.int32,device="cuda"),
                    paged_kv_indices=indices.contiguous(),
                    paged_kv_last_page_len=torch.tensor(last_pages,dtype=torch.int32,device="cuda"),
                    num_qo_heads=14,num_kv_heads=2,head_dim_qk=64,page_size=base.BLOCK,causal=True,
                    sm_scale=kwargs["softmax_scale"],q_data_type=torch.float16,kv_data_type=torch.float16)

                def cuda_attention(**kw):
                    return wrapper.run(kw["q"],(kw["k"],kw["v"]),out=kw["out"])

                functions = dict(baseline=base.original.unified_attention,warps2=clean,flashinfer_fa2=cuda_attention)
                row = dict(**job,q=q,page_size=base.BLOCK,backend="fa2",planning_in_timing=False,correctness={})
                for name,fn in functions.items():
                    row["correctness"][name] = base.validate(fn,kwargs,reference)
                    print("CORRECTNESS",q,name,row["correctness"][name],flush=True)
                row["timings"] = study.measure(functions,kwargs,reference,rng)
                report["jobs"].append(row)
                print("KERNEL_BOUNDARY",job["name"],json.dumps(row["timings"]["variants"]),flush=True)
                (work/"checkpoint.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        report["status"] = "PASS"
    except BaseException:
        report.update(status="FAIL",error=traceback.format_exc())
        raise
    finally:
        report["installed_source_unchanged"] = source is None or source.read_bytes() == original
        (work/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        manifest = {p.name:sha(p.read_bytes()) for p in work.iterdir() if p.is_file()}
        (work/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        shutil.copytree(work,args.output_root/stamp,ignore=shutil.ignore_patterns("__pycache__"))
        exports = args.output_root/"exports"
        exports.mkdir(exist_ok=True)
        exported = exports/(stamp+".zip")
        members = {stamp+"/"+n:h for n,h in manifest.items()}
        members[stamp+"/manifest.json"] = sha((work/"manifest.json").read_bytes())
        with zipfile.ZipFile(exported,"w",zipfile.ZIP_DEFLATED) as z:
            for name in members:
                z.write(work/Path(name).name,name)
            z.writestr("archive_manifest.json",json.dumps(dict(files=members),indent=2))
        with zipfile.ZipFile(exported) as z:
            assert all(sha(z.read(n)) == h for n,h in members.items())
        print("status:",report["status"],flush=True)
        print("export_zip:",exported,flush=True)
        print("export_zip_sha256:",sha(exported.read_bytes()),flush=True)


if __name__ == "__main__":
    main()
