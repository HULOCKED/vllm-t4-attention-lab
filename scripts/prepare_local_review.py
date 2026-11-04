"""Create a local review snapshot; never commit, upload or publish anything."""

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile


def main():
    repo = Path(__file__).resolve().parents[1]
    directories = ('benchmarks', 'cloud', 'contributions', 'docs', 'env', 'kernels',
                   'notebooks', 'patches', 'results', 'scripts')
    suffixes = {'.py', '.md', '.json', '.csv', '.patch', '.txt', '.zip', '.png',
                '.sh', '.ps1', '.ipynb', '.yml', '.yaml', '.toml', '.diff'}
    paths = [repo/n for n in ('README.md', '.gitignore', '.gitattributes')]
    for directory in directories:
        paths.extend(p for p in (repo/directory).rglob('*') if p.is_file()
                     and p.suffix in suffixes and '__pycache__' not in p.parts)
    contents = {p.relative_to(repo).as_posix(): p.read_bytes() for p in sorted(paths)}
    python_files = 0
    for name, data in contents.items():
        if name.endswith('.py'):
            ast.parse(data, filename=name)
            python_files += 1
    verification = json.loads(contents['results/project_verification.json'])
    if verification['status'] != 'EVIDENCE_VERIFIED_WITH_PERFORMANCE_LIMITATION':
        raise RuntimeError('Run verify_project_evidence.py before building the review snapshot.')
    sha = lambda data: hashlib.sha256(data).hexdigest()
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True,
                              capture_output=True, check=True).stdout.strip()
    manifest = dict(schema='local_review_snapshot_v1', published=False,
                    base_git_commit=revision, includes_uncommitted_work=True,
                    python_syntax_files=python_files, gpu_retested_during_packaging=False,
                    evidence_verification_status=verification['status'],
                    files={n: sha(data) for n, data in contents.items()})
    encoded = (json.dumps(manifest, indent=2)+'\n').encode()
    destination = repo/'dist'
    destination.mkdir(exist_ok=True)
    archive = destination/'vllm_cuda_internship_review.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for name, data in sorted({**contents, 'snapshot_manifest.json': encoded}.items()):
            entry = zipfile.ZipInfo('vllm_cuda_internship/'+name, date_time=(2026, 11, 4, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(entry, data)
    with zipfile.ZipFile(archive) as z:
        expected = {'vllm_cuda_internship/'+n for n in contents}
        if set(z.namelist()) != expected | {'vllm_cuda_internship/snapshot_manifest.json'}:
            raise RuntimeError('Snapshot member list differs.')
        for name, digest in manifest['files'].items():
            if sha(z.read('vllm_cuda_internship/'+name)) != digest:
                raise RuntimeError('Snapshot byte mismatch: '+name)
    digest = sha(archive.read_bytes())
    (destination/'snapshot_manifest.json').write_bytes(encoded)
    (destination/'SHA256SUMS').write_text(digest+'  '+archive.name+'\n', encoding='utf-8')
    print(json.dumps(dict(status='LOCAL_REVIEW_READY', files=len(contents),
                          python_syntax_files=python_files, bytes=archive.stat().st_size,
                          sha256=digest, archive=str(archive), published=False), indent=2))


if __name__ == '__main__':
    main()
