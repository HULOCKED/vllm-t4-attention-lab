"""Compare frozen upstream source with tested evidence without executing either."""

import ast
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def functions(data):
    return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(data).body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def main():
    repo = Path(__file__).resolve().parents[1]
    review = repo / "results/artifacts/upstream_review_20261102"
    sources = json.loads((review / "sources.json").read_text(encoding="utf-8-sig"))
    target = "vllm/v1/attention/ops/triton_unified_attention.py"
    source = (review / target.replace("/", "__")).read_bytes()
    entry = next(f for f in sources["files"] if f["path"] == target)
    assert digest(source) == entry["sha256"]
    with zipfile.ZipFile(repo / "results/artifacts/attention_clean_20261101/evidence.zip") as z:
        name = next(n for n in z.namelist() if n.endswith("/attention_original.py"))
        baseline = z.read(name)
    before, after = functions(baseline), functions(source)
    delta = "".join(difflib.unified_diff(baseline.decode().splitlines(keepends=True),
                                      source.decode().splitlines(keepends=True),
                                      fromfile="tested_wheel", tofile=sources["commit"]))
    (review / "upstream_delta.diff").write_text(delta, encoding="utf-8")
    result = dict(upstream_commit=sources["commit"], upstream_sha256=digest(source),
                  tested_baseline_sha256=digest(baseline), sources_equal=source == baseline,
                  changed_functions=[n for n in before.keys() & after.keys() if before[n] != after[n]],
                  added_functions=sorted(after.keys() - before.keys()),
                  removed_functions=sorted(before.keys() - after.keys()), gpu_validation_run=False)
    result["changed_functions"].sort()
    patch = repo / "patches/vllm_0.32.0_sm75_attention_warps2_clean.patch"
    with tempfile.TemporaryDirectory(prefix="attention_upstream_review_") as directory:
        dest = Path(directory) / target
        dest.parent.mkdir(parents=True)
        dest.write_bytes(source)
        check = subprocess.run(["git", "apply", "--check", "--verbose", str(patch)],
                               cwd=directory, capture_output=True, text=True)
        result["patch_apply_check"] = dict(returncode=check.returncode, stderr=check.stderr)
        if check.returncode == 0:
            subprocess.run(["git", "apply", str(patch)], cwd=directory, check=True)
            ast.parse(dest.read_bytes())
            result["patched_syntax"] = "PASS"
            result["patched_upstream_sha256"] = digest(dest.read_bytes())
            subprocess.run(["git", "apply", "--reverse", str(patch)], cwd=directory, check=True)
            assert dest.read_bytes() == source
            result["reverse_exact"] = True
    (review / "compatibility.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
