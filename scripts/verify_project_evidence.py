"""Recompute the six main studies from frozen evidence using only the CPU."""

import json
from pathlib import Path
import subprocess
import sys


def main():
    if sys.flags.optimize:
        raise RuntimeError('Run ordinary Python without -O: the auditors use assertions.')
    repo = Path(__file__).resolve().parents[1]
    artifacts = Path('results/artifacts')
    serving = artifacts/'attention_upstream_e2e_20261103'
    kernel = artifacts/'attention_upstream_kernel_20261103'
    cuda = artifacts/'attention_flashinfer_boundaries_20261104'
    engine = artifacts/'attention_cuda_engine_20261104'
    sass = artifacts/'attention_cuda_codegen_20261104'
    jobs = [
        ('warp_http', 'scripts/analyze_attention_upstream_e2e_evidence.py', [
            '--archive', str(serving/'evidence.zip'), '--expected-sha256',
            '8c32f3473cfec526f1b06a8e4034ff397fb9d6217cc1a865a4aef6666107ab84',
            '--environment-archive', str(artifacts/'attention_upstream_env_20261103/evidence.zip'),
            '--output-dir', str(serving)]),
        ('warp_kernel', 'scripts/analyze_attention_upstream_kernel_evidence.py', [
            '--archive', str(kernel/'evidence.zip'), '--expected-sha256',
            'ec2f78167c34c5d6a3c4aaa74107786171046101fa6b846ce98b9062625b3a52',
            '--serving-audit', str(serving/'audit.json'), '--output-dir', str(kernel)]),
        ('triton_ptx', 'scripts/analyze_attention_codegen_evidence.py', []),
        ('cuda_kernel', 'scripts/analyze_attention_flashinfer_probe.py', [
            '--archive', str(cuda/'evidence.zip'), '--expected-sha256',
            'fc2fa572e41981f45cab722de1dacd0ec4195830619205400efd24118805c6a1',
            '--output-dir', str(cuda), '--study', 'boundaries']),
        ('cuda_engine', 'scripts/analyze_attention_cuda_engine.py', [
            '--archive', str(engine/'evidence.zip'), '--expected-sha256',
            '95cc621aff713f58f7ac8a3ca3779fe2b91f667bee5bef4e37bb1ad595d78e76',
            '--output-dir', str(engine)]),
        ('cuda_sass', 'scripts/analyze_attention_cuda_codegen.py', [
            '--archive', str(sass/'evidence.zip'), '--expected-sha256',
            '85098a8b5e2ff1e5e693ebfa436fdb5dbf8df0f4db16297cee35a6e0b02b57db',
            '--output-dir', str(sass)]),
    ]
    checks = []
    for name, script, arguments in jobs:
        result = subprocess.run([sys.executable, script, *arguments], cwd=repo,
                                text=True, encoding='utf-8', capture_output=True, timeout=180)
        if result.returncode:
            print(result.stdout[-5000:])
            print(result.stderr[-5000:], file=sys.stderr)
            raise RuntimeError('Evidence verification failed: '+name)
        checks.append(dict(study=name, status='PASS'))
        print(name+': PASS', flush=True)
    native = json.loads((repo/engine/'audit.json').read_text(encoding='utf-8'))
    if native['baseline_drift_within_10_percent'] is not False:
        raise RuntimeError('Expected the known q128 drift limitation to remain visible.')
    summary = dict(status='EVIDENCE_VERIFIED_WITH_PERFORMANCE_LIMITATION', checks=checks,
                   gpu_required=False, archived_code_executed=False,
                   limitation='Native CUDA engine q128 A2/A1 baseline drift exceeds 10%; '
                              'no stable q128 performance claim. Other scope limits remain in reports.')
    (repo/'results/project_verification.json').write_text(
        json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(summary['status'])
    print(summary['limitation'])


if __name__ == '__main__':
    main()
