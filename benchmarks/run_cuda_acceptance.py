#!/usr/bin/env python3
"""Actual CUDA DTW acceptance, matched CPU baselines, and held-out query parity."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
CASES=[('smoke',32,24),('quick',128,128),('search-10k',10000,256),('search-100k',100000,256),('pairwise-long',400,5470)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path)
    p.add_argument('--data',type=Path)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--list',action='store_true')
    args=p.parse_args()
    if args.list:
        for name,n,t in CASES: print(f'{name}: N={n}, T={t}, DTW FP64 window=16; CPU 1/{args.threads}, CUDA resident/host paths')
        print('FordA: fixed official training bank and all 128 frozen held-out queries; original one_vs_many parity')
        return
    if args.out is None or args.data is None: p.error('--out and --data are required')
    if args.out.exists(): p.error('refusing to overwrite existing evidence')
    import numpy as np
    import torch
    import echotime
    from echotime import one_vs_many,pairwise_distance_matrix,SearchIndex,_native
    from echotime.cuda import CudaDTWIndex,_extension
    from run_suite import environment,Case,_bank
    assert _native.native_available() and torch.cuda.is_available()
    assert 1<=args.threads<=len(os.sched_getaffinity(0))
    _native.set_similarity_backend('native')
    env=environment(echotime,_native.similarity_backend_info())
    env['gpu']['execution_status']='cuda_dtw_validation_in_progress'
    env['gpu']['note']='Actual FP64 DTW kernel; limited supported domain, not a GEMM proxy.'
    env['torch']=torch.__version__;env['cuda_runtime']=torch.version.cuda
    import contextlib,io
    from threadpoolctl import threadpool_info
    buffer=io.StringIO()
    with contextlib.redirect_stdout(buffer):np.show_config()
    env['numpy_config']=buffer.getvalue();env['threadpools']=threadpool_info()
    env['cuda_source_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (ROOT/'src/echotime/csrc').glob('*')}
    begin=time.perf_counter();ext=_extension();torch.cuda.synchronize()
    report=dict(environment=env,extension_load_seconds=time.perf_counter()-begin,
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        cuda_extension_sha256=hashlib.sha256(Path(ext.__file__).read_bytes()).hexdigest(),
        contract='Finite equal-length univariate FP64 DTW, effective window 0..31; no CPU fallback.',
        argv=sys.argv[1:],cases=[],complete=False,
        memory_scope='Host RSS is process cumulative high-water; CUDA allocated/reserved peaks include resident tensors in the case; no process-global RSS per-case isolation.',
        timing_scope='Repeated fixed-query samples are not population tail latency. Resident-device timing excludes transfers; host paths include query upload and output download, bank build is separate.')
    def write():
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(report,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item())+'\n')
    def equal(actual,expected):
        np.testing.assert_array_equal(np.asarray(actual).view(np.uint64),np.asarray(expected).view(np.uint64))
    def measure(fn,synchronize=False,repeats=5):
        def call():
            if synchronize:torch.cuda.synchronize()
            start=time.perf_counter();v=fn()
            if synchronize:torch.cuda.synchronize()
            return v,time.perf_counter()-start
        value,first=call();call();samples=[]
        for _ in range(repeats):value,elapsed=call();samples.append(elapsed)
        return value,dict(first_seconds=first,samples_seconds=samples,p50_seconds=float(np.median(samples)))
    write()
    for name,n,length in CASES:
        print(name,flush=True)
        case=Case(name,'search','search',n_series=n,n_points=length,metric='dtw',window=16)
        query,bank=_bank(case,20261104)
        row=dict(name=name,n=n,length=length,window=16,bank_sha256=hashlib.sha256(bank.tobytes()).hexdigest(),cpu=[])
        pairwise=name.startswith('pairwise')
        truth=None
        for threads in sorted(set((1,args.threads))):
            os.environ['ECHOTIME_NUM_THREADS']=str(threads)
            fn=(lambda:pairwise_distance_matrix(bank,metric='dtw',layout='rows',window=16,backend='native',n_jobs=threads)) if pairwise else (lambda:one_vs_many(query,bank,metric='dtw',layout='rows',window=16,backend='native',n_jobs=threads))
            ref,timing=measure(fn,repeats=3 if pairwise else 5)
            if truth is not None:equal(ref,truth)
            truth=ref
            cpu=dict(threads=threads,full_scan=timing)
            if not pairwise:
                start=time.perf_counter();cpu_index=SearchIndex.build(bank,target='dtw',layout='rows',window=16,backend='native',n_jobs=threads)
                cpu['index_build_seconds']=time.perf_counter()-start
                hit,cpu['certified_search']=measure(lambda:cpu_index.search(query,k=10))
                ids=np.argsort(truth,kind='stable')[:10]
                np.testing.assert_array_equal(hit.ids,ids);equal(hit.values,truth[ids])
                cpu['certified_stats']=hit.stats
                del cpu_index
            row['cpu'].append(cpu)
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter();index=CudaDTWIndex(bank,window=16);torch.cuda.synchronize()
        row['bank_prepare_upload_seconds']=time.perf_counter()-start
        queries=bank if pairwise else query
        start=time.perf_counter();prepared=index.prepare_queries(queries);torch.cuda.synchronize()
        row['query_prepare_upload_seconds']=time.perf_counter()-start
        actual,row['cuda_resident']=measure(lambda:index.distances_device(prepared),True)
        downloaded,row['result_download']=measure(lambda:actual.cpu().numpy(),True)
        equal(downloaded,truth)
        del downloaded
        actual,row['cuda_host_path']=measure(lambda:index.distances(queries),True)
        equal(actual,truth)
        if not pairwise:
            hit,row['cuda_host_topk']=measure(lambda:index.search(query,k=10),True)
            ids=np.argsort(truth,kind='stable')[:10]
            np.testing.assert_array_equal(hit.ids,ids);equal(hit.values,truth[ids])
            row['returned_ids']=hit.ids;row['returned_values']=hit.values
        row['all_values_bitwise_equal']=True
        row['cuda_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        row['cuda_peak_reserved_bytes']=torch.cuda.max_memory_reserved()
        import resource
        row['process_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        report['cases'].append(row);write()
        del index,prepared,actual,truth,bank
    frozen=np.load(args.data)
    bank,queries=frozen['bank'],frozen['queries']
    index=CudaDTWIndex(bank,window=16)
    checks=[]
    for qi,query in enumerate(queries):
        start=time.perf_counter();ref=one_vs_many(query,bank,metric='dtw',layout='rows',window=16,backend='native',n_jobs=args.threads)
        cpu_time=time.perf_counter()-start
        start=time.perf_counter();actual=index.distances(query);elapsed=time.perf_counter()-start
        equal(actual,ref)
        ids=np.argsort(ref,kind='stable')[:10]
        np.testing.assert_array_equal(np.argsort(actual,kind='stable')[:10],ids)
        checks.append(dict(query=int(frozen['query_ids'][qi]),cpu_seconds=cpu_time,cuda_host_seconds=elapsed,
            bitwise_equal=True,ids=ids,values=actual[ids]))
    report['forda']=dict(bank_count=len(bank),query_count=len(queries),checks=checks,input_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest())
    report['environment']['gpu']['execution_status']='cuda_dtw_executed_and_bitwise_validated_on_recorded_inputs'
    report['complete']=True;write()
    lines=['# Experimental A100 FP64 DTW acceptance','','All recorded vectors were compared bitwise with complete native CPU DTW. No CPU fallback. Supported domain remains finite equal-length univariate sequences, effective window <=31.','','| Case | CPU threads | CPU full scan ms | CUDA resident ms | CUDA host path ms | Host-path speedup |','|---|---:|---:|---:|---:|---:|']
    for row in report['cases']:
        for cpu in row['cpu']:
            c=cpu['full_scan']['p50_seconds'];g=row['cuda_host_path']['p50_seconds']
            lines.append(f"| {row['name']} | {cpu['threads']} | {c*1000:.3f} | {row['cuda_resident']['p50_seconds']*1000:.3f} | {g*1000:.3f} | {c/g:.3f} |")
    lines+=['','Host-path times exclude initial bank build/upload. First-call, preparation, cached CPU Certified/top-k comparisons, memory, all samples and per-query FordA values are in the JSON. Repeated samples do not establish tail-latency guarantees.',f"\nFordA: {len(checks)} held-out queries × {len(bank)} candidates, all original distance values and stable top-10 IDs match."]
    args.out.with_suffix('.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
