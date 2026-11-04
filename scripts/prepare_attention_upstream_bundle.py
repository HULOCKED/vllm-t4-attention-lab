"""Build pinned upstream-file test bundle with CPU-only provenance checks."""

import ast
import base64
import hashlib
import json
import re
from pathlib import Path
import subprocess
import tempfile
import zipfile

repo = Path(__file__).resolve().parents[1]
review = repo / "results/artifacts/upstream_review_20261102"
source = (review / "vllm__v1__attention__ops__triton_unified_attention.py").read_bytes()
expected = "c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da"
assert hashlib.sha256(source).hexdigest() == expected
target = "vllm/v1/attention/ops/triton_unified_attention.py"
patch = repo / "patches/vllm_0.32.0_sm75_attention_warps2_clean.patch"
with tempfile.TemporaryDirectory() as temp:
    p = Path(temp) / target
    p.parent.mkdir(parents=True)
    p.write_bytes(source)
    subprocess.run(["git", "apply", "--check", str(patch)], cwd=temp, check=True)
    subprocess.run(["git", "apply", str(patch)], cwd=temp, check=True)
    candidate = p.read_bytes()
    assert hashlib.sha256(candidate).hexdigest() == "328d266e634f5ab86a9f38ade365b6b6f8e8f43287b9fe0563405dbe9426e2ce"
    subprocess.run(["git", "apply", "--reverse", str(patch)], cwd=temp, check=True)
    assert p.read_bytes() == source
paths = ["benchmarks/bench_attention_upstream_file.py", "benchmarks/bench_attention_boundaries.py",
         "benchmarks/bench_attention_warps.py", "benchmarks/probe_attention_policy.py",
         "kernels/attention_sm75_policy.py", "kernels/__init__.py"]
data = {name: (repo / name).read_bytes() for name in paths}
data.update({"benchmarks/upstream_attention.py": source,
             "benchmarks/upstream_attention_warps2.py": candidate})
for name, content in data.items():
    ast.parse(content, filename=name)
manifest = dict(entrypoint=paths[0], upstream_commit="be09292f0904ae594c5eeca401a926baefb90be5",
                scope="upstream Attention file with wheel dependencies; not full upstream build",
                files={name: hashlib.sha256(content).hexdigest() for name, content in data.items()})
data["bundle_manifest.json"] = json.dumps(manifest, indent=2).encode()
out = repo / "cloud/attention_upstream_file_bundle.zip"
with zipfile.ZipFile(out, "w") as z:
    for name, content in sorted(data.items()):
        info = zipfile.ZipInfo(name, date_time=(2026, 11, 3, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, content)
with zipfile.ZipFile(out) as z:
    assert all(z.read(name) == content for name, content in data.items())
print(json.dumps(dict(status="PASS_CPU_ONLY", syntax_files=8, patch_apply_reverse=True,
                     bundle_bytes=out.stat().st_size, bundle_sha256=hashlib.sha256(out.read_bytes()).hexdigest())))
wrapper = (repo / "cloud/run_attention_boundaries_colab.py").read_text(encoding="utf-8")
wrapper, count = re.subn(r"data=base64\.b64decode\('[^']+'\)",
    "data=base64.b64decode('" + base64.b64encode(out.read_bytes()).decode() + "')", wrapper, count=1)
assert count == 1
wrapper = wrapper.replace("4f3dc7a1aa098a58af3fcfb00f80a0e89c2e709b50a82a931599925ae8eaa2c6",
                          hashlib.sha256(out.read_bytes()).hexdigest())
wrapper = wrapper.replace("BOUNDARY", "UPSTREAM_FILE").replace("boundary", "upstream_file")
wrapper = wrapper.replace("28 cases; installed source will not be edited",
                          "28 cases; upstream file with wheel dependencies; installed source will not be edited")
ast.parse(wrapper)
(repo / "cloud/run_attention_upstream_file_colab.py").write_text(wrapper, encoding="utf-8")
