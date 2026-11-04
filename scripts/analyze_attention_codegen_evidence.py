"""Recount PTX instructions offline; never execute archived Python."""

import hashlib
import json
from pathlib import Path
import re
import zipfile

repo = Path(__file__).resolve().parents[1]
directory = repo / "results/artifacts/attention_codegen_20261103"
sha = lambda b: hashlib.sha256(b).hexdigest()
archive = directory / "evidence.zip"
expected = "f64aa69b893fb1b34bd002b880d0dc49ae3535355b68d24f835e12ea2f50b164"
assert sha(archive.read_bytes()) == expected
with zipfile.ZipFile(archive) as z:
    names = [i.filename for i in z.infolist() if not i.is_dir()]
    manifest = json.loads(z.read("archive_manifest.json"))["files"]
    assert len(names) == len(set(names)) and set(names) == set(manifest) | {"archive_manifest.json"}
    for n,h in manifest.items():
        assert sha(z.read(n)) == h, n
    roots = {n.split("/")[0] for n in manifest}
    assert len(roots) == 1
    root = roots.pop() + "/"
    nested = json.loads(z.read(root+"manifest.json"))
    for n,h in nested.items():
        assert sha(z.read(root+n)) == h
    report = json.loads(z.read(root+"report.json"))
    assert report["status"] == "PASS" and report["installed_source_unchanged"] and not report["sm80_execution"]
    assert report["packages"] == dict(vllm="0.33.0rc1.dev477+gbe09292f0",torch="2.14.0+cu130",triton="3.8.0")
    for name in ("inspect_attention_codegen.py","bench_attention_warps.py"):
        folder = "scripts" if name.startswith("inspect") else "benchmarks"
        assert z.read(root+name) == (repo/folder/name).read_bytes()
    assert sha(z.read(root+"attention_original.py")) == report["original_sha256"] == "c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da"
    assert sha(z.read(root+"attention_candidate.py")) == report["candidate_sha256"] == "328d266e634f5ab86a9f38ade365b6b6f8e8f43287b9fe0563405dbe9426e2ce"
    files = dict(attention_baseline="attention_baseline",attention_warps2="attention_warps2",
                 dot_sm75_executed="dot_sm75",dot_sm80_compile_only="dot_sm80_compile_only")
    rows = {}
    for name, stem in files.items():
        b = z.read(root+stem+".ptx")
        ptx = re.sub(r"//[^\n]*","",b.decode())
        actual = dict(mma_sync=len(re.findall(r"\bmma\.sync\.",ptx)),
                      wmma_mma=len(re.findall(r"\bwmma\.mma\.",ptx)),
                      fma_f32=len(re.findall(r"\bfma\.[^\s;]*f32\b",ptx)))
        saved = report["kernels"][name]
        assert all(saved[k] == v for k,v in actual.items()) and saved["ptx_sha256"] == sha(b)
        if name == "dot_sm80_compile_only":
            assert actual["mma_sync"] > 0 and saved["registers"] is None
        else:
            assert actual["mma_sync"] == actual["wmma_mma"] == 0 and actual["fma_f32"] > 0
        if name.startswith("attention"):
            assert 0 <= saved["scaled_error"] <= 1
        rows[name] = saved
audit = dict(status="PASS",archive_sha256=expected,archive_bytes=archive.stat().st_size,
    files_verified=len(manifest),nested_hashes_verified=len(nested),kernels=rows,
    instruction_counts="static PTX occurrences, not dynamically executed FLOPs",
    sm80_execution=False,installed_source_unchanged=True)
(directory/"audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
print(json.dumps(audit,indent=2))
