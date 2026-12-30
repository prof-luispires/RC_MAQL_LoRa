#!/usr/bin/env python3
"""Read trained nominal policies from the archived temporal/spatial campaign.

No estimator fitting or test-based selection. Replay only the observed input
states; suppress label-dependent error computation (not needed in greedy mode).
Validate all acquired counts, payloads, rounds and proposal counts per row
against the original predictions before releasing descriptive diagnostics.
"""
import argparse, io, zipfile, time, platform, tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import main as core, partial as base, rl, generalization as gen
from threadpoolctl import threadpool_limits

def input_replay(z,sf,mask,group):
    r=SimpleNamespace();n=len(sf);r.n=mask.sum(1).astype(int)
    assert r.n.max()<=rl.W
    r.ids=np.argsort(~mask,axis=1,kind='stable')[:,:rl.W]
    r.valid=np.arange(rl.W)[None,:]<r.n[:,None]
    r.ids=np.where(r.valid,r.ids,rl.STOP)
    r.group=np.where(r.valid,group[np.minimum(r.ids,67)],-1)
    r.sf=np.asarray(sf,dtype=int)-7;r.full=(1<<r.n)-1
    r.err=np.zeros((n,64),np.float32);r.strength=np.zeros((n,64),np.int8)
    intensity=np.where(r.valid,z[np.arange(n)[:,None],np.minimum(r.ids,67)],0)
    for s in range(1,64):
        ix=np.flatnonzero((s&r.full)==s)
        if len(ix):
            use=(rl.BITS&s)!=0
            r.strength[ix,s]=1+np.minimum(3,(intensity[ix][:,use].max(1)*4).astype(int))
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive');p.add_argument('--data',default='data/lorawan_dataset_antwerp.csv');p.add_argument('--splits',default='reference_splits');p.add_argument('--output',default='results/conditional_replay');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1),zipfile.ZipFile(a.archive) as z:
        d=core.get_data(a.data,Path(tmp),5,False);paths=z.namelist();rows=[];audit=[];timing=[]
        args=SimpleNamespace(byte_cap=48,fixed_length=False)
        rng=np.random.default_rng(42)
        for protocol in ('temporal','spatial'):
            tr,va,te,blocks=base.fixed_splits(d,Path(a.splits),protocol)
            f=core.Features().fit(d,tr);x=np.nan_to_num(np.clip((d['raw'][te]-f.lower)/f.scale,0,1))
            support,disp=base.gateway_scores(d['mask'],d['xy'],tr);group=rl.groups_from_support(support,4)
            rep=input_replay(x,d['sf'][te],d['mask'][te],group);all_idx=np.arange(len(te))
            for seed in (42,123,321,777,999):
                prefix=next(n.rsplit('/',1)[0]+'/' for n in paths if n.endswith(f'/q_{protocol}_{seed}_compact_vdn.npz'))
                pred=pd.read_csv(io.BytesIO(z.read(prefix+f'pred_{protocol}_{seed}_nominal.csv.gz')),compression='gzip')
                tables={}
                for method in ('individual_q','cooperative_vdn','compact_vdn','resilient_vdn'):
                    with np.load(io.BytesIO(z.read(prefix+f'q_{protocol}_{seed}_{method}.npz'))) as npz:
                        tables[method]=SimpleNamespace(q=npz['q'])
                gate=pd.read_csv(io.BytesIO(z.read(prefix+f'gate_{protocol}_{seed}.csv')))
                for m in ('individual_q','cooperative_vdn','compact_vdn','validation_guard'):
                    def run(j,trace=False):
                        if m=='validation_guard':
                            return gen.evaluate_gate(rep,j,2,4,gate,lambda k,i:rl.simulate(rep,i,2,k,tables.get(k),4,disp,rng,args,trace=trace))
                        return rl.simulate(rep,j,2,m,tables[m],4,disp,rng,args,trace=trace)
                    y=run(all_idx,True)
                    ref=pred[pred.policy.eq(m)].set_index('row_id').loc[d['rowid'][te]]
                    for a1,b1 in [('queries','acquired'),('bytes','application_bytes'),('rounds','rounds'),('proposals','proposals')]:
                        assert np.array_equal(y[a1],ref[b1].to_numpy()),(protocol,seed,m,a1)
                    audit.append(dict(protocol=protocol,seed=seed,policy=m,rows=len(te),exact_match=True))
                    if m!='validation_guard':
                        for bn in range(5):
                            ix=y['first_bin']==bn;N=int(ix.sum())
                            rows.append(dict(protocol=protocol,seed=seed,policy=m,first_rssi_bin=bn,n=N,second_queries=int((ix&(y['queries']==2)).sum()),voluntary_stop_after_first=int((ix&(y['queries']==1)&y['stop']).sum()),byte_exit_after_first=int((ix&(y['queries']==1)&y['byte_exit']).sum()),cross_group_second=int((ix&(y['queries']==2)&(y['first_group']!=y['second_group'])).sum())))
                    if seed==42:
                        # Time a deterministic subset of 200 batch-one controller calls.
                        # Excludes file I/O, frozen MLP, GPS, masks compilation, transport and trace.
                        j=np.random.default_rng(123).choice(all_idx,200,replace=False)
                        for i in j[:10]:run(np.array([i]))
                        times=[]
                        for i in j:
                            start=time.perf_counter_ns();run(np.array([i]));times.append((time.perf_counter_ns()-start)/1000.)
                        timing.append(dict(protocol=protocol,seed=seed,policy=m,n=len(times),median_us=np.median(times),p95_us=np.quantile(times,.95),cpu=platform.processor() or platform.machine(),python=platform.python_version(),numpy=np.__version__,threads=1))
                print(protocol,seed,'verified all policies',flush=True)
        pd.DataFrame(rows).to_csv(out/'conditional_stopping.csv',index=False)
        pd.DataFrame(audit).to_csv(out/'replay_audit.csv',index=False)
        pd.DataFrame(timing).to_csv(out/'controller_timing.csv',index=False)
if __name__=='__main__':main()
