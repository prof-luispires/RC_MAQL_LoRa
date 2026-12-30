#!/usr/bin/env python3
"""Pooled conditional block bootstrap from V0.7 focused compact prediction archives.
Average matched errors across seeds before block resampling; seeds are not
independent test sets. The archive must contain all 5 seeds and all requested
fault/protocol predictions with the focused retained policies and cap two.
"""
import argparse,gzip,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
SEEDS=(42,123,321,777,999)
CONTRASTS=[('compact_vdn','cooperative_vdn'),('compact_vdn','individual_q'),('resilient_vdn','compact_vdn'),('resilient_vdn','resilient_individual'),('validation_guard','dispersion'),('validation_guard','compact_vdn'),('validation_guard','resilient_vdn'),('validation_guard','individual_q')]
def compute(path,protocols,faults,seeds,resamples):
 rows=[]
 with zipfile.ZipFile(path) as z:
  for protocol in protocols:
   for fault in faults:
    tables=[]
    for seed in seeds:
     names=[n for n in z.namelist() if n.endswith(f'/pred_{protocol}_{seed}_{fault}.csv.gz') or n==f'pred_{protocol}_{seed}_{fault}.csv.gz']
     if len(names)!=1:raise ValueError(f'Expected unique prediction {protocol}/{seed}/{fault}')
     with z.open(names[0]) as f,gzip.GzipFile(fileobj=f) as g:
      c=pd.read_csv(g,usecols=['row_id','block','policy','budget','error_m'])
     t=c.loc[c.budget.eq(2)&c.policy.isin({a for p in CONTRASTS for a in p})].pivot(index=['row_id','block'],columns='policy',values='error_m').sort_index()
     if t.isna().any().any() or any(a not in t for p in CONTRASTS for a in p):raise ValueError('Missing paired predictions')
     tables.append(t)
    if not all(t.index.equals(tables[0].index) and t.columns.equals(tables[0].columns) for t in tables):raise ValueError('Unmatched test membership')
    t=sum(tables)/len(seeds);_,j=np.unique(t.index.get_level_values('block'),return_inverse=True)
    counts=np.bincount(j);draw=np.random.default_rng(20261228).integers(len(counts),size=(resamples,len(counts)))
    for a,b in CONTRASTS:
     d=t[a]-t[b];v=np.bincount(j,weights=d.to_numpy());dist=v[draw].sum(1)/counts[draw].sum(1);lo,hi=np.quantile(dist,[.025,.975])
     rows.append(dict(protocol=protocol,fault=fault,budget=2,contrast=f'{a}-{b}',mean_delta_m=d.mean(),ci95_low_m=lo,ci95_high_m=hi,blocks=len(counts),seeds=len(seeds),resamples=resamples))
 return pd.DataFrame(rows)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--zip',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--protocols',nargs='+',default=['temporal','spatial']);p.add_argument('--faults',nargs='+',default=['nominal','drop30','top_gateway','group_outage','drop50','bias_minus6','bias_plus6','noise6','compound']);p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));p.add_argument('--resamples',type=int,default=10000);a=p.parse_args();compute(a.zip,a.protocols,a.faults,a.seeds,a.resamples).to_csv(a.output,index=False)
