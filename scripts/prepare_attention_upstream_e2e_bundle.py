"""Freeze the exact upstream serving experiment and its complete Colab cell."""

import ast
import base64
import hashlib
import json
from pathlib import Path
import zipfile

repo = Path(__file__).resolve().parents[1]
paths = ["benchmarks/bench_attention_upstream_e2e.py", "benchmarks/bench_attention_e2e.py",
         "benchmarks/bench_attention_e2e_clean.py", "benchmarks/bench_attention_warps.py",
         "benchmarks/probe_attention_policy.py", "kernels/attention_sm75_policy.py", "kernels/__init__.py"]
contents = {p: (repo / p).read_bytes() for p in paths}
for name, content in contents.items():
    ast.parse(content, filename=name)
with zipfile.ZipFile(repo / "cloud/attention_clean_repeat_bundle.zip") as z:
    for name in paths[1:]:
        assert z.read(name) == contents[name], "Previously tested helper changed: " + name
manifest = dict(entrypoint=paths[0], upstream_commit="be09292f0904ae594c5eeca401a926baefb90be5",
                scope="Full serving with exact official commit wheel and its resolved dependencies",
                files={p: hashlib.sha256(b).hexdigest() for p, b in contents.items()})
contents["bundle_manifest.json"] = json.dumps(manifest, indent=2).encode()
bundle = repo / "cloud/attention_upstream_e2e_bundle.zip"
with zipfile.ZipFile(bundle, "w") as z:
    for name, content in sorted(contents.items()):
        info = zipfile.ZipInfo(name, date_time=(2026, 11, 3, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, content)
digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
wrapper = '''# LIVE_UPSTREAM_E2E_20261103 -- run only this complete cell.
from pathlib import Path
import base64, hashlib, io, json, os, signal, subprocess, tempfile, zipfile
from IPython.display import display, HTML
p = Path('/content/vllm_upstream_be09292/.venv/bin/python')
assert p.is_file(), 'Exact upstream environment is missing; run its installer first'
root = Path('/content/attention_upstream_e2e_backup')
root.mkdir(exist_ok=True)
print('Runtime backup only; retrieve ZIP before ending the session', flush=True)
data = base64.b64decode('BUNDLE_BASE64')
assert hashlib.sha256(data).hexdigest() == 'BUNDLE_SHA256'
work = Path(tempfile.mkdtemp(prefix='upstream_e2e_bundle_'))
with zipfile.ZipFile(io.BytesIO(data)) as z:
    for n in z.namelist():
        assert not Path(n).is_absolute() and '..' not in Path(n).parts
    z.extractall(work)
manifest = json.loads((work/'bundle_manifest.json').read_text())
for name, expected in manifest['files'].items():
    assert hashlib.sha256((work/name).read_bytes()).hexdigest() == expected
command = [str(p), '-u', str(work/manifest['entrypoint']), '--output-root', str(root)]
print('UPSTREAM_E2E_BUNDLE_VERIFIED', flush=True)
lines = []
proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, bufsize=1, start_new_session=True)
try:
    for line in proc.stdout:
        lines.append(line)
        print(line, end='', flush=True)
    rc = proc.wait()
except BaseException:
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=45)
    except subprocess.TimeoutExpired:
        print('Source restoration was not confirmed; inspect the run before continuing', flush=True)
    raise
exports = [s.split('export_zip:',1)[1].strip() for s in lines if s.startswith('export_zip:')]
hashes = [s.split('export_zip_sha256:',1)[1].strip() for s in lines if s.startswith('export_zip_sha256:')]
assert len(exports) == len(hashes) == 1, 'No verified export; inspect the error above'
exported = Path(exports[0])
exported.resolve().relative_to((root/'exports').resolve())
b = exported.read_bytes()
assert hashlib.sha256(b).hexdigest() == hashes[0]
with zipfile.ZipFile(io.BytesIO(b)) as z:
    archive = json.loads(z.read('archive_manifest.json'))
    for name, expected in archive['files'].items():
        assert hashlib.sha256(z.read(name)).hexdigest() == expected
    report = json.loads(z.read(next(n for n in z.namelist() if n.endswith('/report.json'))))
print('UPSTREAM_E2E_EXPORT_VERIFIED', len(b), hashes[0], report['status'], flush=True)
display(HTML('<a download="'+exported.name+'" href="data:application/zip;base64,'+
             base64.b64encode(b).decode()+'">Download verified upstream_e2e ZIP</a>'))
assert rc == 0 and report['status'] == 'PASS' and report['source_restored']
print('UPSTREAM_E2E_STUDY_COMPLETE', flush=True)
'''.replace('BUNDLE_BASE64', base64.b64encode(bundle.read_bytes()).decode()).replace('BUNDLE_SHA256', digest)
ast.parse(wrapper)
(repo / "cloud/run_attention_upstream_e2e_colab.py").write_text(wrapper, encoding="utf-8")
print(json.dumps(dict(status="PASS_CPU_ONLY", files=len(paths), frozen_helpers_unchanged=True,
                     bundle_bytes=bundle.stat().st_size, bundle_sha256=digest)))
