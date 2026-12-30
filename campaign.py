#!/usr/bin/env python3
"""Parallel independent seed runs; preserve each seed and aggregate successful results."""
import argparse, concurrent.futures, json, os, subprocess, sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import main as core

def main():
    p=argparse.ArgumentParser(description=__doc__,add_help=False);p.add_argument('--jobs',type=int,required=True);p.add_argument('--workers',type=int,default=20);p.add_argument('--seeds',nargs='+',type=int,default=[42,123,321,777,999]);p.add_argument('--output',default='results/v08');a,rest=p.parse_known_args()
    if len(set(a.seeds))!=len(a.seeds) or not a.seeds or a.workers<1 or a.jobs<1:raise ValueError('Valid distinct seeds and positive workers/jobs required')
    jobs=min(a.jobs,a.workers,len(a.seeds));threads=max(1,min(4,a.workers//jobs));out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Use empty output directory')
    subs=out/'subruns';subs.mkdir();meta=dict(version='V0.8 gate ablations and statistical inference',status='running',jobs=jobs,threads_per_job=threads,seeds=a.seeds,child_args=rest);core.js(out/'manifest.json',meta)
    def run(seed):
        dest=subs/f'seed_{seed}';env=os.environ.copy();env.update({x:str(threads) for x in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')});env['MPLBACKEND']='Agg'
        cmd=[sys.executable,str(Path(__file__).with_name('rl.py')),*rest,'--seeds',str(seed),'--output',str(dest),'--workers',str(threads)]
        with open(subs/f'seed_{seed}.log','w') as f: r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
        if r.returncode:raise RuntimeError(f'Seed {seed} failed; see {subs}/seed_{seed}.log')
        m=json.loads((dest/'manifest.json').read_text());assert m['status']=='completed';print(f'Seed {seed} completed',flush=True);return dest,m
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex: result=list(ex.map(run,a.seeds))
        hashes={m['data_sha256'] for _,m in result};assert len(hashes)==1
        for name in ('metrics','paired','rl_training','mlp_tuning','training','validation'):
            pd.concat([pd.read_csv(d/f'{name}.csv') for d,_ in result],ignore_index=True).to_csv(out/f'{name}.csv',index=False)
        df=pd.read_csv(out/'metrics.csv');s=df.groupby(['protocol','fault','policy','budget','byte_cap']).agg(mean_m=('mean_m','mean'),median_m=('median_m','mean'),p95_m=('p95_m','mean'),seed_sd_mean=('mean_m','std'),queries=('mean_queries','mean'),application_bytes=('mean_application_bytes','mean'),zero_evidence_pct=('zero_evidence_pct','mean'),rounds=('mean_rounds','mean'),gate_cooperative_pct=('gate_cooperative_pct','mean'),rssi_clip_pct=('rssi_clip_pct','mean'),seeds=('seed','nunique')).reset_index();s.to_csv(out/'summary.csv',index=False)
        for (pr,fl),v in s.groupby(['protocol','fault']):
            fig,ax=plt.subplots(figsize=(8,5))
            for m,t in v.groupby('policy'):
                t=t.sort_values('application_bytes');ax.plot(t.application_bytes,t.mean_m,marker='o',label=m)
            ax.set(xlabel='Mean modeled application payload (bytes)',ylabel='Mean geodesic error (m)',title=f'{pr}: {fl}');ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(out/f'frontier_{pr}_{fl}.pdf');plt.close(fig)
        meta.update(status='completed',data_sha256=hashes.pop(),child_manifests=[m for _,m in result]);core.js(out/'manifest.json',meta)
    except Exception as e:
        meta.update(status='failed',error=str(e));core.js(out/'manifest.json',meta);raise
if __name__=='__main__':main()
