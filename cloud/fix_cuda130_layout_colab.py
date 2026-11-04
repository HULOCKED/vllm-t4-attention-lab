# LIVE_CUDA130_LINK_LAYOUT_20261104 -- complete Colab cell.
from pathlib import Path
import json
import subprocess
import tempfile

sdk = Path('/content/cuda_toolchain_130/nvidia/cu13')
assert (sdk/'bin/nvcc').is_file()
runtime = [p for p in sdk.rglob('libcudart.so*') if p.is_file()]
print('CUDA runtime libraries:', [str(p) for p in runtime], flush=True)
assert runtime, 'The pinned runtime library is missing'
library = next((p for p in runtime if p.name == 'libcudart.so.13'), runtime[0])
lib64 = sdk/'lib64'
lib64.mkdir(exist_ok=True)
link = lib64/'libcudart.so'
if not link.exists():
    link.symlink_to(library.resolve())
assert link.resolve() == library.resolve() or link.is_file()
work = Path(tempfile.mkdtemp(prefix='cuda130_link_probe_'))
src = work/'probe.cpp'
src.write_text('extern "C" int cuda_link_probe() { return 0; }\n')
command = ['g++','-shared','-fPIC',str(src),'-L'+str(lib64),'-L'+str(lib64/'stubs'),
           '-Wl,--no-as-needed','-lcudart','-lcuda','-o',str(work/'probe.so')]
result = subprocess.run(command,text=True,capture_output=True)
print(result.stdout,result.stderr,flush=True)
report_path = sdk.parents[1]/'toolchain_report.json'
report = json.loads(report_path.read_text())
report['link_layout'] = dict(runtime_library=str(library),link=str(link),command=command,
                            returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
report_path.write_text(json.dumps(report,indent=2))
assert result.returncode == 0, 'SDK linker probe failed'
print('CUDA130_LINK_READY',flush=True)
