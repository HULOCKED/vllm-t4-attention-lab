"""Audit native-engine A/B/A raw records without running archived code."""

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
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--expected-sha256',required=True)
    parser.add_argument('--output-dir',required=True,type=Path)
    args = parser.parse_args()
    sha = lambda b: hashlib.sha256(b).hexdigest()
    assert sha(args.archive.read_bytes()) == args.expected_sha256
    repo = Path(__file__).resolve().parents[1]
    rows = []
    with zipfile.ZipFile(args.archive) as z:
        manifest = json.loads(z.read('archive_manifest.json'))['files']
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        assert len(names) == len(set(names)) and set(names) == set(manifest)|{'archive_manifest.json'}
        for n,h in manifest.items():
            assert sha(z.read(n)) == h,n
        roots = {n.split('/')[0] for n in manifest}
        assert len(roots) == 1
        root = roots.pop()+'/'
        load = lambda n: json.loads(z.read(root+n))
        nested = load('manifest.json')
        for n,h in nested.items():
            assert sha(z.read(root+n)) == h
        report,data = load('report.json'),load('workload.json')
        assert report['status'] == 'PASS' and report['installed_source_unchanged']
        assert report['model'] == data['model'] == 'Qwen/Qwen2.5-0.5B-Instruct'
        assert report['revision'] == data['revision'] == '7ae557604adf67be50417f59c2c2f167def9a775'
        for n in ('bench_attention_cuda_engine.py','bench_attention_e2e_clean.py','bench_attention_e2e.py'):
            assert z.read(root+n) == (repo/'benchmarks'/n).read_bytes(),n
        original = z.read(root+'backend_original.py')
        candidate = z.read(root+'backend_experimental_sm75.py')
        assert sha(original) == report['backend_original_sha256'] == 'bd5dd636e7979b81160c263f6a659cad6d7995f11429bcc41b310da8a6af80f5'
        assert sha(candidate) == report['backend_candidate_sha256']
        old = b'return capability >= DeviceCapability(8, 0) and capability <= DeviceCapability('
        assert original.count(old) == 1 and original.replace(old,old.replace(b'(8, 0)',b'(7, 5)'),1) == candidate
        assert len(data['cases']) == 12 and len(data['measured_order']) == 48
        phases = report['phases']
        logs = {}
        for name,backend in (('A1_triton','TRITON_ATTN'),('B_flashinfer','FLASHINFER'),('A2_triton','TRITON_ATTN')):
            p = phases[name]
            assert p == load(name+'_responses.json') and p['backend'] == backend
            assert p['packages']['vllm'] == '0.33.0rc1.dev477+gbe09292f0'
            assert len(p['warmup']) == 24 and [r['case_id'] for r in p['requests']] == data['measured_order']
            assert len(p['decode_smoke']['token_ids']) == 16
            for i,r in enumerate(p['requests']):
                assert len(r['token_ids']) == len(r['logprobs']) == 1
                assert math.isfinite(r['latency_ms']) and r['latency_ms'] > 0
                assert r['prompt_tokens'] == len(data['cases'][r['case_id']]['token_ids'])
                rows.append(dict(phase=name,index=i,**{k:r[k] for k in ('case_id','prompt_tokens','latency_ms')}))
            text = z.read(root+name+'.log').decode(errors='replace')
            assert 'Using AttentionBackendEnum.'+backend+' backend.' in text
            assert 'ENGINE_WARMUP_READY '+backend in text and 'ENGINE_TIMED '+backend+' 48' in text
            timed = text.split('ENGINE_WARMUP_READY '+backend,1)[1].split('ENGINE_TIMED '+backend+' 48',1)[0]
            logs[name] = dict(timed_jit_warning='JIT compilation during inference' in timed,
                              timed_error='ERROR' in timed)
        maximum = 0.0
        a = phases['A1_triton']
        for name in ('B_flashinfer','A2_triton'):
            b = phases[name]
            pairs = list(zip(a['warmup'],b['warmup']))+list(zip(a['requests'],b['requests']))
            pairs.append((a['decode_smoke'],b['decode_smoke']))
            for x,y in pairs:
                assert x['token_ids'] == y['token_ids']
                assert len(x['logprobs']) == len(y['logprobs']) == len(x['token_ids'])
                assert all(math.isfinite(v) for v in x['logprobs']+y['logprobs'])
                maximum = max(maximum,*(abs(v-w) for v,w in zip(x['logprobs'],y['logprobs'])))
        assert maximum == report['output_check']['max_selected_logprob_error'] and maximum <= 0.01
        summary = []
        for saved in report['summary']:
            q = saved['q']
            medians = {n:statistics.median(r['latency_ms'] for r in p['requests'] if r['prompt_tokens']==q)
                       for n,p in phases.items()}
            assert medians == saved['medians_ms']
            ratio = ((medians['A1_triton']+medians['A2_triton'])/2)/medians['B_flashinfer']
            assert ratio == saved['speedup']
            summary.append(dict(**saved,latency_reduction_percent=100*(1-1/ratio)))
        audit = dict(status='PASS',archive_sha256=args.expected_sha256,files_verified=len(manifest),
                     timed_requests=len(rows),metric=report['metric'],source_restored=True,
                     output_check=report['output_check'],logs=logs,summary=summary,
                     baseline_drift_within_10_percent=all(0.9<=s['baseline_drift']<=1.1 for s in summary))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    with (args.output_dir/'engine_latency.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(audit,indent=2))


if __name__ == '__main__':
    main()
