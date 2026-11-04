"""Build and syntax-check the boundary study bundle without importing GPU code."""

import ast
import hashlib
import json
from pathlib import Path
import zipfile

repo = Path(__file__).resolve().parents[1]
paths = ["benchmarks/bench_attention_boundaries.py", "benchmarks/bench_attention_warps.py",
         "benchmarks/probe_attention_policy.py", "kernels/attention_sm75_policy.py", "kernels/__init__.py"]
contents = {name: (repo / name).read_bytes() for name in paths}
for name, data in contents.items():
    ast.parse(data, filename=name)
tree = ast.parse(contents[paths[0]])
job_function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "jobs")
namespace = {}
exec(compile(ast.Module(body=[job_function], type_ignores=[]), "isolated_jobs", "exec"), namespace)
jobs = namespace["jobs"]()
assert len(jobs) == 28 and len({job["name"] for job in jobs}) == 28
assert any(job["spec"] == [(128, 2048)] for job in jobs)
assert any(job["spec"] == [(2001, 2048)] for job in jobs)
assert all(q > 0 and p >= 0 for job in jobs for q, p in job["spec"])
manifest = dict(entrypoint=paths[0], jobs=len(jobs),
                files={name: hashlib.sha256(data).hexdigest() for name, data in contents.items()})
contents["bundle_manifest.json"] = json.dumps(manifest, indent=2).encode()
output = repo / "cloud/attention_boundary_bundle.zip"
with zipfile.ZipFile(output, "w") as z:
    for name, data in sorted(contents.items()):
        info = zipfile.ZipInfo(name, date_time=(2026, 11, 2, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, data)
with zipfile.ZipFile(output) as z:
    assert all(z.read(name) == data for name, data in contents.items())
print(json.dumps(dict(status="PASS_CPU_ONLY", syntax_files=len(paths), jobs=len(jobs),
                     bytes=output.stat().st_size, bundle_sha256=hashlib.sha256(output.read_bytes()).hexdigest())))
