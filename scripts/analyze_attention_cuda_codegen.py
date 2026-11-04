"""Verify archived CUDA SASS and its exact profiled symbol without executing it."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--expected-sha256', required=True)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    sha = lambda b: hashlib.sha256(b).hexdigest()
    assert sha(args.archive.read_bytes()) == args.expected_sha256
    repo = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(args.archive) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        manifest = json.loads(z.read('archive_manifest.json'))['files']
        assert len(names) == len(set(names))
        assert set(names) == set(manifest) | {'archive_manifest.json'}
        for name, digest in manifest.items():
            assert sha(z.read(name)) == digest, name
        roots = {name.split('/')[0] for name in manifest}
        assert len(roots) == 1
        root = roots.pop() + '/'
        load = lambda name: json.loads(z.read(root + name))
        nested = load('manifest.json')
        assert {root+n for n in nested} == set(manifest) - {root+'manifest.json'}
        for name, digest in nested.items():
            assert sha(z.read(root+name)) == digest, name
        report = load('report.json')
        assert report['status'] == 'PASS' and report['installed_source_unchanged']
        assert (report['q'], report['prefix'], report['page_size']) == (964, 0, 16)
        assert report['gpu'] == 'Tesla T4'
        assert report['packages'] == {
            'vllm': '0.33.0rc1.dev477+gbe09292f0', 'torch': '2.14.0+cu130',
            'triton': '3.8.0', 'flashinfer-python': '0.7.2.post1'}
        for name in ('bench_attention_cuda_codegen.py', 'bench_attention_warps.py'):
            assert z.read(root+name) == (repo/'benchmarks'/name).read_bytes(), name
        error = report['correctness']
        assert all(math.isfinite(v) and v >= 0 for v in error.values())
        assert error['max_scaled_error'] <= 1
        binary = z.read(root+'compiled_prefill.so')
        assert binary.startswith(b'\x7fELF')
        assert len(binary) == report['binary_bytes']
        assert sha(binary) == report['binary_sha256']
        sass = z.read(root+'sass.txt')
        raw = z.read(root+'sass_raw.txt')
        assert sha(sass) == report['sass_sha256']
        assert b'sm_75' in sass and b'sm_75' in raw
        trace = load('trace.json')
        launched = [e['name'] for e in trace['traceEvents'] if e.get('cat') == 'kernel']
        assert launched == report['gpu_kernels'] and len(launched) == 1
        normalize = lambda name: re.sub(r'\s+', '', name.removeprefix('void '))
        functions, excerpts = [], []
        for section in re.split(r'Function\s*:\s*', sass.decode())[1:]:
            name = section.splitlines()[0].strip()
            matching = [n for n in launched if normalize(n) == normalize(name)]
            count = len(re.findall(r'\bHMMA\.', section))
            functions.append(dict(name=name, hmma_static=count, matched_launched_kernels=matching))
            if matching:
                instructions = [line for line in section.splitlines() if re.search(r'\bHMMA\.', line)]
                excerpts.append('Function : '+name+'\nStatic HMMA instructions: '+str(count)+'\n'
                                +'\n'.join(instructions[:8]))
        assert functions == report['functions']
        matched = [f for f in functions if f['matched_launched_kernels']]
        assert len(matched) == 1 and matched[0]['hmma_static'] > 0
        assert report['exact_launched_symbol_has_hmma'] is True
        audit = dict(status='PASS', archive_sha256=args.expected_sha256,
                     files_verified=len(manifest), functions_verified=len(functions),
                     exact_launched_symbol_has_hmma=True, matched_functions=matched,
                     binary_sha256=report['binary_sha256'], correctness=error,
                     source_unchanged=True,
                     limitation='Static SM75 SASS plus an exact runtime symbol match; '
                                'not dynamic instruction counts or hardware utilization counters.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'audit.json').write_text(json.dumps(audit, indent=2)+'\n', encoding='utf-8')
    (args.output_dir/'matched_sass_excerpt.txt').write_text('\n\n'.join(excerpts)+'\n', encoding='utf-8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
