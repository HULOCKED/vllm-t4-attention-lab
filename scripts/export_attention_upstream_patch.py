"""Export the exact GPU-tested upstream candidate and verify apply/reverse."""

import ast
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

repo = Path(__file__).resolve().parents[1]
archive = repo/"results/artifacts/attention_upstream_e2e_20261103/evidence.zip"
sha = lambda b: hashlib.sha256(b).hexdigest()
assert sha(archive.read_bytes()) == "8c32f3473cfec526f1b06a8e4034ff397fb9d6217cc1a865a4aef6666107ab84"
with zipfile.ZipFile(archive) as z:
    root = next(n.rsplit("/",1)[0] for n in z.namelist() if n.endswith("/report.json"))
    original = z.read(root+"/attention_original.py")
    candidate = z.read(root+"/attention_clean_warps2.py")
assert sha(original) == "c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da"
assert sha(candidate) == "328d266e634f5ab86a9f38ade365b6b6f8e8f43287b9fe0563405dbe9426e2ce"
ast.parse(candidate)
target = "vllm/v1/attention/ops/triton_unified_attention.py"
diff = "diff --git a/"+target+" b/"+target+"\n"+"".join(difflib.unified_diff(
    original.decode().splitlines(keepends=True),candidate.decode().splitlines(keepends=True),
    fromfile="a/"+target,tofile="b/"+target))
path = repo/"patches/vllm_be09292f0_sm75_attention_warps2.patch"
path.write_text(diff,encoding="utf-8")
with tempfile.TemporaryDirectory(prefix="upstream_patch_check_") as directory:
    file = Path(directory)/target
    file.parent.mkdir(parents=True)
    file.write_bytes(original)
    for args in (("--check",),(),("--reverse","--check"),("--reverse",)):
        subprocess.run(["git","apply",*args,str(path)],cwd=directory,check=True,capture_output=True)
        if not args:
            assert file.read_bytes() == candidate
    assert file.read_bytes() == original
result = dict(status="PASS",patch_sha256=sha(path.read_bytes()),source_sha256=sha(original),
              candidate_sha256=sha(candidate),exact_gpu_tested_source=True,apply_reverse=True)
(repo/"results/artifacts/attention_upstream_e2e_20261103/patch_checks.json").write_text(
    json.dumps(result,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result))
