"""Retarget the frozen kernel study to the exact commit wheel environment.

Keep the old executed script unchanged. Emit a separately named standalone
runner so both environments' evidence retains its original source identity.
"""

import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import zipfile

repo = Path(__file__).resolve().parents[1]
source = (repo / "benchmarks/bench_attention_upstream_file.py").read_text(encoding="utf-8")
source = source.replace('"""Test a pinned upstream Attention file using frozen wheel dependencies.\n\nThis is isolated-file validation, NOT a build or E2E test of the upstream repo.\nNo installed source is modified. Reuses the frozen numerical/timing harness.\n"""',
    '"""Kernel regression/performance on the exact official pinned-commit wheel.\n\nNo installed source is modified. Serving is validated by the separate A/B/A.\n"""')
source = source.replace('from importlib.metadata import version', 'from importlib.metadata import version, distribution')
source = source.replace('dict(vllm="0.32.0", torch="2.13.0+cu130", triton="3.7.1")',
    'dict(vllm="0.33.0rc1.dev477+gbe09292f0", torch="2.14.0+cu130", triton="3.8.0")')
source = source.replace('if sha(installed) != study.policy.BASELINE_SHA256:', 'if installed != upstream:')
source = source.replace('attention_upstream_file_', 'attention_upstream_kernel_')
source = source.replace('schema="upstream_attention_file_v1"', 'schema="upstream_attention_kernel_v1"')
source = source.replace('scope="pinned upstream Attention file with vLLM wheel dependencies; not full-upstream E2E"',
    'scope="exact official commit wheel and dependencies; isolated kernel study"')
source = source.replace('        torch.backends.cuda.matmul.allow_tf32 = False',
    '''        provenance = json.loads(distribution("vllm").read_text("direct_url.json"))
        if f"https://wheels.vllm.ai/{COMMIT}/" not in provenance["url"]:
            raise RuntimeError("Unexpected official wheel provenance")
        report["wheel_provenance"] = provenance
        torch.backends.cuda.matmul.allow_tf32 = False''')
assert '0.32.0' not in source and 'study.policy.BASELINE_SHA256' not in source
ast.parse(source)
entry = "benchmarks/bench_attention_upstream_kernel.py"
(repo / entry).write_text(source, encoding="utf-8")
names = [entry, "benchmarks/bench_attention_boundaries.py", "benchmarks/bench_attention_warps.py",
         "benchmarks/probe_attention_policy.py", "kernels/attention_sm75_policy.py", "kernels/__init__.py"]
contents = {n: (repo/n).read_bytes() for n in names}
with zipfile.ZipFile(repo/"cloud/attention_upstream_file_bundle.zip") as z:
    for n in names[1:]:
        assert contents[n] == z.read(n), "Previously tested helper changed: " + n
    for n in ("benchmarks/upstream_attention.py", "benchmarks/upstream_attention_warps2.py"):
        contents[n] = z.read(n)
for n, b in contents.items():
    ast.parse(b, filename=n)
contents["bundle_manifest.json"] = json.dumps(dict(entrypoint=entry,
    files={n: hashlib.sha256(b).hexdigest() for n, b in contents.items()}), indent=2).encode()
bundle = repo/"cloud/attention_upstream_kernel_bundle.zip"
with zipfile.ZipFile(bundle,"w") as z:
    for n, b in sorted(contents.items()):
        info = zipfile.ZipInfo(n,date_time=(2026,11,3,0,0,0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info,b)
digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
wrapper = (repo/"cloud/run_attention_upstream_e2e_colab.py").read_text(encoding="utf-8")
wrapper, count = re.subn(r"data = base64.b64decode\('[^']+'\)",
    "data = base64.b64decode('" + base64.b64encode(bundle.read_bytes()).decode() + "')", wrapper, count=1)
assert count == 1
wrapper, count = re.subn(r"assert hashlib.sha256\(data\).hexdigest\(\) == '[a-f0-9]+'",
    "assert hashlib.sha256(data).hexdigest() == '" + digest + "'", wrapper, count=1)
assert count == 1
wrapper = wrapper.replace("UPSTREAM_E2E", "UPSTREAM_KERNEL").replace("upstream_e2e", "upstream_kernel")
wrapper = wrapper.replace("report['source_restored']", "report['installed_source_unchanged']")
ast.parse(wrapper)
(repo/"cloud/run_attention_upstream_kernel_colab.py").write_text(wrapper,encoding="utf-8")
print(json.dumps(dict(status="PASS_CPU_ONLY",bundle_bytes=bundle.stat().st_size,bundle_sha256=digest)))
