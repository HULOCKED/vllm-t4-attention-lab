"""Scoped native-engine A/B/A: Triton versus existing FlashInfer FA2.

Experimental SM75 admission for the fixed FP16 14/2/64 model only. This is
validation of an existing backend direction, not a proposed duplicate PR.
The backend file is restored even if a child fails. Metric excludes HTTP.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def worker(args):
    from vllm import LLM, SamplingParams
    from importlib.metadata import version
    data = json.loads(args.workload.read_text())
    llm = LLM(model=MODEL,revision=REVISION,tokenizer_revision=REVISION,dtype='half',
              max_model_len=2048,max_num_seqs=8,max_num_batched_tokens=2048,
              gpu_memory_utilization=0.8,attention_backend=args.backend,block_size=16,
              enable_prefix_caching=False,generation_config='vllm',seed=0)
    params = SamplingParams(temperature=0,max_tokens=1,logprobs=1,ignore_eos=True)
    row = dict(backend=args.backend,packages={n:version(n) for n in ('vllm','torch','triton','flashinfer-python')},
               warmup=[],requests=[])

    def generate(case_id, output_tokens=1):
        case = data['cases'][case_id]
        settings = params if output_tokens == 1 else SamplingParams(
            temperature=0,max_tokens=output_tokens,logprobs=1,ignore_eos=True)
        start = time.perf_counter_ns()
        result = llm.generate([dict(prompt_token_ids=case['token_ids'])],settings,use_tqdm=False)[0]
        elapsed = (time.perf_counter_ns()-start)/1e6
        out = result.outputs[0]
        return dict(case_id=case_id,prompt_tokens=len(case['token_ids']),latency_ms=elapsed,
                    token_ids=list(out.token_ids),logprobs=[float(p[t].logprob) for p,t in zip(out.logprobs,out.token_ids)])

    for _ in range(2):
        for key in data['cases']:
            row['warmup'].append(generate(key))
    row['decode_smoke'] = generate('english_128',16)
    print('ENGINE_WARMUP_READY',args.backend,flush=True)
    for i,key in enumerate(data['measured_order']):
        row['requests'].append(generate(key))
        args.result.write_text(json.dumps(row,indent=2))
        if (i+1)%12 == 0:
            print('ENGINE_TIMED',args.backend,i+1,flush=True)
    args.result.write_text(json.dumps(row,indent=2))


def main(args):
    import bench_attention_e2e_clean as clean
    from transformers import AutoTokenizer
    assert args.output_root.is_dir()
    source = Path(distribution('vllm').locate_file('vllm/v1/attention/backends/flashinfer.py'))
    original = source.read_bytes()
    assert sha(original) == 'bd5dd636e7979b81160c263f6a659cad6d7995f11429bcc41b310da8a6af80f5'
    anchor = 'return capability >= DeviceCapability(8, 0) and capability <= DeviceCapability('
    assert original.decode().count(anchor) == 1
    candidate = original.decode().replace(anchor,anchor.replace('(8, 0)','(7, 5)'),1).encode()
    stamp = datetime.now(timezone.utc).strftime('attention_cuda_engine_%Y%m%d_%H%M%S_%f_utc')
    work = Path(tempfile.mkdtemp(prefix='attention_cuda_engine_'))
    for name in (Path(__file__).name,'bench_attention_e2e_clean.py','bench_attention_e2e.py'):
        shutil.copy2(Path(__file__).parent/name,work/name)
    (work/'backend_original.py').write_bytes(original)
    (work/'backend_experimental_sm75.py').write_bytes(candidate)
    report = dict(status='RUNNING',metric='warm synchronous LLM.generate wall time, one output token, concurrency=1; no HTTP',
                  model=MODEL,revision=REVISION,backend_original_sha256=sha(original),
                  backend_candidate_sha256=sha(candidate),phases={},
                  attribution='Scoped existing FlashInfer SM75 admission direction; upstream PR #55380 already exists',
                  sampler='VLLM_USE_FLASHINFER_SAMPLER=0 for every phase')
    def restore_on_signal(signum,frame):
        raise KeyboardInterrupt('Signal '+str(signum)+'; restoring backend')
    signal.signal(signal.SIGTERM,restore_on_signal)
    try:
        data = clean.workload(AutoTokenizer.from_pretrained(MODEL,revision=REVISION),4)
        workload = work/'workload.json'
        workload.write_text(json.dumps(data,indent=2))
        environment = os.environ.copy()
        sdk = Path('/content/cuda_toolchain_130/nvidia/cu13')
        environment.update(CUDA_HOME=str(sdk),MAX_JOBS='2',TORCH_CUDA_ARCH_LIST='7.5',
                           VLLM_USE_FLASHINFER_SAMPLER='0',VLLM_WORKER_MULTIPROC_METHOD='spawn')
        environment['PATH'] = str(Path(sys.executable).parent)+os.pathsep+str(sdk/'bin')+os.pathsep+environment['PATH']
        for name,backend,selected in (('A1_triton','TRITON_ATTN',original),
                                      ('B_flashinfer','FLASHINFER',candidate),
                                      ('A2_triton','TRITON_ATTN',original)):
            assert source.read_bytes() in (original,candidate)
            source.write_bytes(selected)
            result = work/(name+'_responses.json')
            command = [sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--backend',backend,
                       '--workload',str(workload),'--result',str(result)]
            print('ENGINE_PHASE_START',name,flush=True)
            with (work/(name+'.log')).open('w') as log:
                proc = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                        text=True,bufsize=1,env=environment,start_new_session=True)
                try:
                    for line in proc.stdout:
                        log.write(line)
                        log.flush()
                        if any(word in line for word in ('ENGINE_','ERROR','Traceback','Using AttentionBackendEnum')):
                            print(line,end='',flush=True)
                    assert proc.wait() == 0, name+' failed; inspect archived log'
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        proc.wait(timeout=45)
            row = json.loads(result.read_text())
            assert len(row['requests']) == 48 and len(row['warmup']) == 24
            report['phases'][name] = row
            (work/'checkpoint.json').write_text(json.dumps(report,indent=2))
        reference = report['phases']['A1_triton']
        maximum = 0.0
        for name in ('B_flashinfer','A2_triton'):
            actual = report['phases'][name]
            pairs = list(zip(reference['warmup'],actual['warmup']))+list(zip(reference['requests'],actual['requests']))
            pairs.append((reference['decode_smoke'],actual['decode_smoke']))
            for a,b in pairs:
                assert a['token_ids'] == b['token_ids'], 'Generated tokens differ'
                maximum = max(maximum,*(abs(x-y) for x,y in zip(a['logprobs'],b['logprobs'])))
        assert maximum <= 0.01
        report['output_check'] = dict(token_ids_match=True,max_selected_logprob_error=maximum,atol=0.01)
        report['summary'] = []
        for q in (128,512,964,2001):
            medians = {n:statistics.median(r['latency_ms'] for r in p['requests'] if r['prompt_tokens']==q)
                       for n,p in report['phases'].items()}
            speedup = ((medians['A1_triton']+medians['A2_triton'])/2)/medians['B_flashinfer']
            row = dict(q=q,medians_ms=medians,speedup=speedup,baseline_drift=medians['A2_triton']/medians['A1_triton'])
            report['summary'].append(row)
            print('ENGINE_SUMMARY',json.dumps(row),flush=True)
        report['status'] = 'PASS'
    except BaseException:
        report.update(status='FAIL',error=traceback.format_exc())
        raise
    finally:
        if source.read_bytes() in (original,candidate):
            source.write_bytes(original)
        report['installed_source_unchanged'] = source.read_bytes() == original
        (work/'report.json').write_text(json.dumps(report,indent=2))
        paths = [p for p in work.iterdir() if p.is_file()]
        manifest = {p.name:sha(p.read_bytes()) for p in paths}
        (work/'manifest.json').write_text(json.dumps(manifest,indent=2))
        shutil.copytree(work,args.output_root/stamp,ignore=shutil.ignore_patterns('__pycache__'))
        exports = args.output_root/'exports'
        exports.mkdir(exist_ok=True)
        exported = exports/(stamp+'.zip')
        members = {stamp+'/'+n:h for n,h in manifest.items()}
        members[stamp+'/manifest.json'] = sha((work/'manifest.json').read_bytes())
        with zipfile.ZipFile(exported,'w',zipfile.ZIP_DEFLATED) as z:
            for n in members:
                z.write(work/Path(n).name,n)
            z.writestr('archive_manifest.json',json.dumps(dict(files=members),indent=2))
        print('status:',report['status'],flush=True)
        print('export_zip:',exported,flush=True)
        print('export_zip_sha256:',sha(exported.read_bytes()),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--backend')
    parser.add_argument('--workload',type=Path)
    parser.add_argument('--result',type=Path)
    args = parser.parse_args()
    worker(args) if args.worker else main(args)
