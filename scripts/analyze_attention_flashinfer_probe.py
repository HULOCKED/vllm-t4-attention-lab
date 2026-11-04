"""Offline audit of same-input CUDA FA2 and Triton kernel measurements."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--expected-sha256', required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--study', choices=('probe','boundaries'), default='probe')
    args = parser.parse_args()
    sha = lambda b: hashlib.sha256(b).hexdigest()
    assert sha(args.archive.read_bytes()) == args.expected_sha256
    repo = Path(__file__).resolve().parents[1]
    samples = []
    with zipfile.ZipFile(args.archive) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        manifest = json.loads(z.read('archive_manifest.json'))['files']
        assert len(names) == len(set(names)) and set(names) == set(manifest) | {'archive_manifest.json'}
        for name,h in manifest.items():
            assert sha(z.read(name)) == h, name
        roots = {n.split('/')[0] for n in manifest}
        assert len(roots) == 1
        root = roots.pop()+'/'
        nested = json.loads(z.read(root+'manifest.json'))
        for n,h in nested.items():
            assert sha(z.read(root+n)) == h
        report = json.loads(z.read(root+'report.json'))
        assert report['status'] == 'PASS' and report['installed_source_unchanged']
        assert report['original_sha256'] == 'c1cf2300c99f5dc1fb297d7e556620842ab53c64c5ecda4c6ba89fb8e16215da'
        assert report['candidate_sha256'] == '328d266e634f5ab86a9f38ade365b6b6f8e8f43287b9fe0563405dbe9426e2ce'
        entry = 'bench_attention_flashinfer_'+args.study+'.py'
        for name in (entry,'bench_attention_boundaries.py',
                     'bench_attention_warps.py','probe_attention_policy.py'):
            assert z.read(root+name) == (repo/'benchmarks'/name).read_bytes(), name
        sdk = json.loads(z.read(root+'toolchain_report.json'))
        assert sdk['status'] == 'PASS' and sdk['compile_returncode'] == 0 and 'V13.0.88' in sdk['nvcc_version']
        if args.study == 'probe':
            assert [j['q'] for j in report['jobs']] == [128,964]
        else:
            assert len(report['jobs']) == len({j['name'] for j in report['jobs']}) == 28
            assert sum(j['page_size'] == 32 for j in report['jobs']) == 2
            assert sum(len(j['spec']) > 1 for j in report['jobs']) == 1
        for job in report['jobs']:
            assert job['planning_in_timing'] is False and job['backend'] == 'fa2'
            timing = job['timings']
            assert len(timing['orders']) == 7
            for order in timing['orders']:
                assert sorted(order) == ['baseline','flashinfer_fa2','warps2']
            for name,row in timing['variants'].items():
                error = job['correctness'][name]['max_scaled_error']
                assert math.isfinite(error) and 0 <= error <= 1
                values = row['samples_us']
                assert len(values) == 7 and all(math.isfinite(x) and x > 0 for x in values)
                assert statistics.median(values) == row['median_us']
                ratio = statistics.median(a/b for a,b in zip(timing['variants']['baseline']['samples_us'],values))
                assert row['paired_speedup_median'] == ratio
                samples.extend(dict(q=job['q'],variant=name,round=i,gpu_us=x) for i,x in enumerate(values))
        audit = dict(status='PASS',archive_sha256=args.expected_sha256,
                     files_verified=len(manifest),nested_hashes_verified=len(nested),
                     packages=report['packages'],toolchain=sdk,gpu=report['gpu'],
                     installed_source_unchanged=True,timing_samples=len(samples),jobs=report['jobs'])
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    with (args.output_dir/'gpu_samples.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    print(json.dumps(dict(status='PASS',timing_samples=len(samples),jobs=report['jobs']),indent=2))


if __name__ == '__main__':
    main()
