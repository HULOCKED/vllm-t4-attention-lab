"""Inspect SM75 FA2 SASS and record a real q964 CUDA launch; no source edit."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,required=True)
    args = parser.parse_args()
    sdk = Path('/content/cuda_toolchain_130/nvidia/cu13')
    os.environ['CUDA_HOME'] = str(sdk)
    os.environ['PATH'] = str(Path(sys.executable).parent)+os.pathsep+str(sdk/'bin')+os.pathsep+os.environ['PATH']
    import torch
    import flashinfer
    import bench_attention_warps as base
    assert torch.cuda.get_device_capability() == (7,5) and args.output_root.is_dir()
    source = Path(distribution('vllm').locate_file('vllm/v1/attention/backends/flashinfer.py'))
    original = source.read_bytes()
    assert sha(original) == 'bd5dd636e7979b81160c263f6a659cad6d7995f11429bcc41b310da8a6af80f5'
    stamp = datetime.now(timezone.utc).strftime('attention_cuda_codegen_%Y%m%d_%H%M%S_%f_utc')
    work = Path(tempfile.mkdtemp(prefix='attention_cuda_codegen_'))
    shutil.copy2(__file__,work/Path(__file__).name)
    shutil.copy2(base.__file__,work/'bench_attention_warps.py')
    report = dict(status='RUNNING',gpu=torch.cuda.get_device_name(),q=964,prefix=0,page_size=16,
                  packages={n:version(n) for n in ('vllm','torch','triton','flashinfer-python')})
    try:
        tool = Path(distribution('triton').locate_file('triton/backends/nvidia/bin/cuobjdump'))
        assert tool.is_file()
        base.BLOCK = 16
        with torch.inference_mode():
            kwargs, reference = base.fixture([(964,0)],20261104)
            workspace = torch.empty(128*1024*1024,dtype=torch.uint8,device='cuda')
            wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace,kv_layout='NHD',backend='fa2')
            pages = (964+15)//16
            wrapper.plan(qo_indptr=kwargs['cu_seqlens_q'],
                paged_kv_indptr=torch.tensor([0,pages],dtype=torch.int32,device='cuda'),
                paged_kv_indices=kwargs['block_table'][0,:pages].contiguous(),
                paged_kv_last_page_len=torch.tensor([(964-1)%16+1],dtype=torch.int32,device='cuda'),
                num_qo_heads=14,num_kv_heads=2,head_dim_qk=64,page_size=16,causal=True,
                sm_scale=kwargs['softmax_scale'],q_data_type=torch.float16,kv_data_type=torch.float16)
            def run(**kw):
                return wrapper.run(kw['q'],(kw['k'],kw['v']),out=kw['out'])
            report['correctness'] = base.validate(run,kwargs,reference)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as prof:
                run(**kwargs)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(work/'trace.json'))
        trace = json.loads((work/'trace.json').read_text())
        report['gpu_kernels'] = [e['name'] for e in trace['traceEvents'] if e.get('cat')=='kernel']
        assert any('BatchPrefill' in n for n in report['gpu_kernels'])
        modules = [p for p in Path('/root/.cache/flashinfer').rglob('*.so') if
                   '/75/' in str(p) and p.name.startswith('batch_prefill_with_kv_cache_dtype_q_f16_dtype_kv_f16_dtype_o_f16_dtype_idx_i32_head_dim_qk_64_head_dim_vo_64_')]
        assert len(modules) == 1
        binary = modules[0]
        command = [str(tool),'--dump-sass',str(binary)]
        result = subprocess.run(command,text=True,capture_output=True,timeout=90)
        (work/'sass_raw.txt').write_text(result.stdout)
        (work/'cuobjdump_stderr.txt').write_text(result.stderr)
        assert result.returncode == 0 and 'sm_75' in result.stdout
        demangled = subprocess.run(['c++filt'],input=result.stdout,text=True,capture_output=True,timeout=90)
        assert demangled.returncode == 0
        (work/'sass.txt').write_text(demangled.stdout)
        sections = re.split(r'Function\s*:\s*',demangled.stdout)
        functions = []
        normalize = lambda s: re.sub(r'\s+','',s.removeprefix('void '))
        for section in sections[1:]:
            name = section.splitlines()[0].strip()
            hmma = len(re.findall(r'\bHMMA\.',section))
            matching = [n for n in report['gpu_kernels'] if normalize(n)==normalize(name)]
            functions.append(dict(name=name,hmma_static=hmma,matched_launched_kernels=matching))
        report.update(tool=str(tool),tool_sha256=sha(tool.read_bytes()),command=command,
                      binary=str(binary),binary_bytes=binary.stat().st_size,binary_sha256=sha(binary.read_bytes()),
                      sass_sha256=sha(demangled.stdout.encode()),functions=functions,
                      static_instruction_note='Static binary instructions; not hardware utilization counters')
        assert any(f['hmma_static'] > 0 for f in functions)
        report['exact_launched_symbol_has_hmma'] = any(f['hmma_static'] > 0 and f['matched_launched_kernels'] for f in functions)
        if binary.stat().st_size <= 10*1024*1024:
            shutil.copy2(binary,work/'compiled_prefill.so')
        report['status'] = 'PASS'
        print('CUDA_SASS_PROOF',json.dumps({k:report[k] for k in ('gpu_kernels','exact_launched_symbol_has_hmma','binary_sha256')}),flush=True)
    except BaseException:
        report.update(status='FAIL',error=traceback.format_exc())
        raise
    finally:
        report['installed_source_unchanged'] = source.read_bytes() == original
        (work/'report.json').write_text(json.dumps(report,indent=2))
        manifest = {p.name:sha(p.read_bytes()) for p in work.iterdir() if p.is_file()}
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
    main()
