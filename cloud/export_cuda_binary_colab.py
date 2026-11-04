# LIVE_CUDA_BINARY_EXPORT_20261104
from pathlib import Path
import hashlib,json,zipfile
from google.colab import files
p=sorted(Path('/content/attention_cuda_codegen_backup/exports').glob('*.zip'))[-1]
with zipfile.ZipFile(p) as z:
    r=json.loads(z.read(next(n for n in z.namelist() if n.endswith('/report.json'))))
    assert r['status']=='PASS' and r['installed_source_unchanged']
    print('EXACT_LAUNCHED_SYMBOL_HAS_HMMA',r['exact_launched_symbol_has_hmma'],flush=True)
print('FULL_BINARY_EXPORT',p.name,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
files.download(str(p))
