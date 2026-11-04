# LIVE_CUDA_BINARY_INSPECTION_20261104
import subprocess
p='/content/vllm_upstream_be09292/.venv/bin/python'
code=r'''
from importlib.metadata import distribution
from pathlib import Path
import hashlib,shutil
p=Path(distribution('vllm').locate_file('vllm/v1/attention/backends/flashinfer.py'))
h=hashlib.sha256(p.read_bytes()).hexdigest()
print('BACKEND_RESTORED_SHA',h)
assert h=='bd5dd636e7979b81160c263f6a659cad6d7995f11429bcc41b310da8a6af80f5'
for name in ('triton','nvidia-cuda-nvcc'):
 d=distribution(name)
 for f in d.files or []:
  if f.name in ('cuobjdump','nvdisasm'):
   print('CUDA_INSPECTION_TOOL',d.locate_file(f))
for name in ('cuobjdump','nvdisasm'):
 print('PATH_TOOL',name,shutil.which(name))
for f in Path('/root/.cache/flashinfer').rglob('*.so'):
 if 'batch_prefill' in f.name:
  print('COMPILED_PREFILL_MODULE',f)
'''
result=subprocess.run([p,'-c',code],capture_output=True,text=True)
print(result.stdout,flush=True)
print(result.stderr,flush=True)
assert result.returncode==0
