"""Package the bounded PTX inspection without changing frozen GPU studies."""

import ast
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import zipfile

repo = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--study",choices=("codegen","flashinfer_probe","flashinfer_boundaries","cuda_engine","cuda_codegen"),default="codegen")
args = parser.parse_args()
entry = ("scripts/inspect_attention_codegen.py" if args.study == "codegen" else
         "benchmarks/bench_attention_"+args.study+".py")
if args.study == "flashinfer_boundaries":
    text = (repo/"benchmarks/bench_attention_flashinfer_probe.py").read_text(encoding="utf-8")
    before = '''            for q in (128,964):
                base.BLOCK = 16
                kwargs, reference = base.fixture([(q,0)],20261103+q)
                pages = (q+15)//16'''
    after = '''            for index, job in enumerate(study.jobs()):
                q = job["spec"][0][0]
                base.BLOCK = job["page"]
                kwargs, reference = base.fixture(job["spec"],20261104+index)
                counts = [(n+p+base.BLOCK-1)//base.BLOCK for n,p in job["spec"]]
                starts = [0]
                for count in counts:
                    starts.append(starts[-1]+count)
                indices = torch.cat([kwargs["block_table"][i,:count] for i,count in enumerate(counts)])
                last_pages = [(n+p-1)%base.BLOCK+1 for n,p in job["spec"]]'''
    assert text.count(before) == 1
    text = text.replace(before,after)
    text = text.replace('torch.tensor([0,pages],dtype=torch.int32,device="cuda")',
                        'torch.tensor(starts,dtype=torch.int32,device="cuda")')
    text = text.replace('kwargs["block_table"][0,:pages].contiguous()', 'indices.contiguous()')
    text = text.replace('torch.tensor([(q-1)%16+1],dtype=torch.int32,device="cuda")',
                        'torch.tensor(last_pages,dtype=torch.int32,device="cuda")')
    text = text.replace('head_dim_qk=64,page_size=16,causal=True',
                        'head_dim_qk=64,page_size=base.BLOCK,causal=True')
    text = text.replace('dict(q=q,page_size=16,backend="fa2",planning_in_timing=False,correctness={})',
                        'dict(**job,q=q,page_size=base.BLOCK,backend="fa2",planning_in_timing=False,correctness={})')
    text = text.replace('attention_flashinfer_probe_', 'attention_flashinfer_boundaries_')
    text = text.replace('"KERNEL_PROBE",q,', '"KERNEL_BOUNDARY",job["name"],')
    ast.parse(text)
    (repo/entry).write_text(text,encoding="utf-8")
paths = [entry, "benchmarks/bench_attention_warps.py"]
if args.study != "codegen":
    paths += ["benchmarks/bench_attention_boundaries.py","benchmarks/probe_attention_policy.py",
              "kernels/attention_sm75_policy.py","kernels/__init__.py"]
if args.study == "cuda_engine":
    paths += ["benchmarks/bench_attention_e2e_clean.py","benchmarks/bench_attention_e2e.py"]
contents = {n: (repo / n).read_bytes() for n in paths}
with zipfile.ZipFile(repo / "cloud/attention_upstream_file_bundle.zip") as z:
    contents[str(Path(entry).parent/"upstream_attention_warps2.py")] = z.read("benchmarks/upstream_attention_warps2.py")
for name, b in contents.items():
    ast.parse(b, filename=name)
contents["bundle_manifest.json"] = json.dumps(dict(entrypoint=entry,
    files={n: hashlib.sha256(b).hexdigest() for n,b in contents.items()}), indent=2).encode()
bundle = repo / ("cloud/attention_"+args.study+"_bundle.zip")
with zipfile.ZipFile(bundle, "w") as z:
    for n,b in sorted(contents.items()):
        info = zipfile.ZipInfo(n,date_time=(2026,11,3,0,0,0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info,b)
digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
wrapper = (repo / "cloud/run_attention_upstream_kernel_colab.py").read_text(encoding="utf-8")
wrapper,count = re.subn(r"data = base64.b64decode\('[^']+'\)",
    "data = base64.b64decode('"+base64.b64encode(bundle.read_bytes()).decode()+"')",wrapper,count=1)
assert count == 1
wrapper,count = re.subn(r"assert hashlib.sha256\(data\).hexdigest\(\) == '[a-f0-9]+'",
    "assert hashlib.sha256(data).hexdigest() == '"+digest+"'",wrapper,count=1)
assert count == 1
wrapper = wrapper.replace("UPSTREAM_KERNEL", args.study.upper()).replace("upstream_kernel", args.study)
ast.parse(wrapper)
(repo/("cloud/run_attention_"+args.study+"_colab.py")).write_text(wrapper,encoding="utf-8")
print(json.dumps(dict(status="PASS_CPU_ONLY",bundle_sha256=digest,bundle_bytes=bundle.stat().st_size)))
