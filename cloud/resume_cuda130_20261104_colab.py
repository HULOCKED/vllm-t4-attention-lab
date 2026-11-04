# LIVE_CUDA_RESUME_20261104
import sys, shutil, subprocess
from pathlib import Path
subprocess.run(['nvidia-smi'],check=True)
if shutil.which('uv') is None:
    subprocess.run([sys.executable,'-m','pip','install','-q','uv'],check=True)
"""Complete Colab cell: install the exact official upstream wheel separately."""

from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
import base64
import hashlib
import json
import shutil
import subprocess
import traceback
from urllib.parse import urljoin, urlparse, unquote
from urllib.request import urlopen
import zipfile
from IPython.display import HTML, display

COMMIT = "be09292f0904ae594c5eeca401a926baefb90be5"
INDEX = f"https://wheels.vllm.ai/{COMMIT}/cu130/vllm/"
ROOT = Path("/content/vllm_upstream_be09292")
PYTHON = ROOT / ".venv/bin/python"
ROOT.mkdir(exist_ok=True)
stamp = datetime.now(timezone.utc).strftime("upstream_install_%Y%m%d_%H%M%S_utc")
artifacts = ROOT / stamp
artifacts.mkdir()
report = dict(status="RUNNING", commit=COMMIT, index=INDEX,
              environment=str(PYTHON), started_utc=datetime.now(timezone.utc).isoformat())


def run(command):
    print("RUN", command, flush=True)
    with (artifacts / "install.log").open("a", encoding="utf-8") as log:
        p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        if p.wait() != 0:
            raise RuntimeError(f"Command failed with exit code {p.returncode}")


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.hrefs.extend(v for k, v in attrs if k == "href")


try:
    run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is missing; do not use the notebook environment as a fallback")
    index_bytes = urlopen(INDEX, timeout=60).read()
    (artifacts / "wheel_index.html").write_bytes(index_bytes)
    parser = Links()
    parser.feed(index_bytes.decode())
    urls = [urljoin(INDEX, h) for h in parser.hrefs if "x86_64.whl" in h]
    if len(urls) != 1:
        raise RuntimeError("Expected exactly one x86_64 wheel")
    wheel_url = urls[0]
    if urlparse(wheel_url).hostname != "wheels.vllm.ai" or COMMIT not in wheel_url:
        raise RuntimeError("Unexpected wheel origin")
    report.update(wheel_url=wheel_url, wheel_filename=unquote(wheel_url.split("/")[-1]))
    if not PYTHON.is_file():
        run([uv, "venv", "--python", "3.12.3", str(ROOT / ".venv")])
    run([uv, "pip", "install", "--python", str(PYTHON), "--torch-backend=cu130",
         "--only-binary=:all:", wheel_url])
    run([uv, "pip", "check", "--python", str(PYTHON)])
    probe = '''import hashlib, json, pathlib, sys
from importlib.metadata import distributions, distribution
import torch, triton, vllm, vllm._custom_ops
p=pathlib.Path(vllm.__file__).parent/'v1/attention/ops/triton_unified_attention.py'
h=hashlib.sha256(p.read_bytes()).hexdigest()
assert h=='c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da'
assert 'be09292f0' in vllm.__version__, vllm.__version__
assert torch.cuda.get_device_capability()==(7,5)
a=torch.randn((16,16),device='cuda',dtype=torch.float16)
b=a@a
torch.cuda.synchronize()
assert torch.isfinite(b).all().item()
assert hasattr(torch.ops._C,'fused_add_rms_norm')
data=dict(status='PASS',python=sys.version,torch=torch.__version__,triton=triton.__version__,
vllm=vllm.__version__,gpu=torch.cuda.get_device_name(),source_sha256=h,
dependency_versions=sorted((d.metadata['Name'],d.version) for d in distributions() if d.metadata['Name']),
direct_url=json.loads(distribution('vllm').read_text('direct_url.json')))
pathlib.Path(sys.argv[1]).write_text(json.dumps(data,indent=2))
print('EXACT_UPSTREAM_ENV_READY',vllm.__version__,torch.__version__,triton.__version__)
'''
    (artifacts / "probe.py").write_text(probe, encoding="utf-8")
    run([str(PYTHON), str(artifacts / "probe.py"), str(artifacts / "environment.json")])
    report["status"] = "PASS"
except BaseException:
    report["status"] = "FAIL"
    report["error"] = traceback.format_exc()
    print(report["error"], flush=True)
finally:
    (artifacts / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts.iterdir() if p.is_file()}
    archive = ROOT / (stamp + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(artifacts / name, name)
        z.writestr("manifest.json", json.dumps(files, indent=2))
    b = archive.read_bytes()
    print("INSTALL_REPORT", report["status"], archive, len(b), hashlib.sha256(b).hexdigest(), flush=True)
    display(HTML('<a download="'+archive.name+'" href="data:application/zip;base64,'+
                 base64.b64encode(b).decode()+'">Download exact upstream environment report</a>'))
if report["status"] != "PASS":
    raise RuntimeError("Exact upstream environment is not ready; inspect the saved report")

# LIVE_CUDA130_TOOLCHAIN_20261103 -- complete independent Colab cell.
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import tempfile

python = Path('/content/vllm_upstream_be09292/.venv/bin/python')
target = Path('/content/cuda_toolchain_130')
pins = ['nvidia-cuda-nvcc==13.0.88', 'nvidia-cuda-crt==13.0.88',
        'nvidia-nvvm==13.0.88', 'nvidia-cuda-runtime==13.0.96',
        'nvidia-cuda-cccl==13.0.85']
assert python.is_file() and shutil.which('uv')
target.mkdir(exist_ok=True)
command = [shutil.which('uv'), 'pip', 'install', '--python', str(python),
           '--target', str(target), '--only-binary=:all:', *pins]
print('Standalone SDK only; the vLLM environment packages remain unchanged', flush=True)
proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, bufsize=1)
lines = []
for line in proc.stdout:
    lines.append(line)
    print(line, end='', flush=True)
assert proc.wait() == 0, 'Standalone CUDA 13.0 SDK installation failed'
sdk = target / 'nvidia/cu13'
nvcc = sdk / 'bin/nvcc'
assert nvcc.is_file() and (sdk / 'include/cuda_runtime.h').is_file()
text = subprocess.check_output([str(nvcc), '--version'], text=True)
assert 'release 13.0' in text and 'V13.0.88' in text
work = Path(tempfile.mkdtemp(prefix='cuda130_compile_probe_'))
source = work / 'probe.cu'
source.write_text('#include <cuda_runtime.h>\n#include <cooperative_groups.h>\n'
                  '#include <cuda_fp16.h>\nextern "C" __global__ void probe() {}\n')
result = subprocess.run([str(nvcc), '-cubin', '-arch=sm_75', str(source), '-o', str(work/'probe.cubin')],
                        text=True, capture_output=True)
print(result.stdout, result.stderr, flush=True)
report = dict(status='PASS' if result.returncode == 0 else 'FAIL', pins=pins,
              target=str(target), cuda_home=str(sdk), nvcc_version=text,
              compile_returncode=result.returncode, compile_stdout=result.stdout,
              compile_stderr=result.stderr, install_output=''.join(lines),
              sm75_cubin_sha256=(hashlib.sha256((work/'probe.cubin').read_bytes()).hexdigest()
                                  if result.returncode == 0 else None))
(target/'toolchain_report.json').write_text(json.dumps(report, indent=2))
assert result.returncode == 0, 'CUDA 13.0 compiler/header probe failed; inspect saved report'
print('CUDA130_TOOLCHAIN_READY', sdk, flush=True)
