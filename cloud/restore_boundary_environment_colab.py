from pathlib import Path
from datetime import datetime, timezone
import os, shutil, subprocess, sys
print('LIVE_RESTORE_20261102',datetime.now(timezone.utc).isoformat(),flush=True)
def run(command):
    print('RUN',command,flush=True)
    proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    for line in proc.stdout: print(line,end='',flush=True)
    if proc.wait()!=0: raise RuntimeError('Command failed')
run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'])
if shutil.which('uv') is None: run([sys.executable,'-m','pip','install','-q','uv'])
uv=shutil.which('uv')
p=Path('/content/vllm-env/bin/python')
print('BEFORE_ENV',p.is_file(),'DRIVE',Path('/content/gdrive/MyDrive').is_dir(),flush=True)
if not p.is_file(): run([uv,'venv','--python','3.12.3','/content/vllm-env'])
run([uv,'pip','install','--python',str(p),'--torch-backend=cu130','--only-binary=:all:','vllm==0.32.0','torch==2.13.0','triton==3.7.1'])
run([uv,'pip','check','--python',str(p)])
run([str(p),'-c',"import torch,triton,vllm,hashlib,pathlib; print(torch.__version__,triton.__version__,vllm.__version__,torch.cuda.get_device_name()); assert torch.cuda.get_device_capability()==(7,5); p=pathlib.Path(vllm.__file__).parent/'v1/attention/ops/triton_unified_attention.py'; assert hashlib.sha256(p.read_bytes()).hexdigest()=='a1d13e015969ce0b80a1024ba9e9703bfa50481cd9aa7d8f893f6cc955e657a1'"])
from google.colab import drive
if not Path('/content/gdrive/MyDrive').is_dir():
    m=Path('/content/gdrive')
    assert not m.exists() or not any(m.iterdir()), 'Mount directory nonempty'
    drive.mount('/content/gdrive')
assert p.is_file() and Path('/content/gdrive/MyDrive/vllm_project_backup').is_dir()
print('LIVE_ENV_AND_DRIVE_READY_20261102',datetime.now(timezone.utc).isoformat(),flush=True)
