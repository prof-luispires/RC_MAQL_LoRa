#!/usr/bin/env python3
"""Paired test-block bootstrap after within-row averaging across the five seeds.
Usage: python src/paired_v05.py --adaptive path.zip --fixed path.zip --output paired.csv
This is descriptive conditional inference, not a resampling of independent trained models.
"""
import argparse,gzip,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
CONTRASTS=[('cooperative_vdn',x) for x in ('independent_q','coordinated_iql','individual_q','dispersion','bandit')]+[('coordinated_iql','independent_q')]
SEEDS=[42,123,321,777,999]
def compute(path,mode):
    out=[]; z=zipfile.ZipFile(path)
    for proto in ('temporal','spatial'):
        allseed=[]
        for seed in SEEDS:
            name=next(n for n in z.namelist() if n.endswith(f'/pred_{proto}_{seed}_nominal.csv.gz'))
            with z.open(name) as f, gzip.GzipFile(fileobj=f) as g:
                chunks=[]
                for c in pd.read_csv(g,usecols=['row_id','block','policy','budget','error_m'],chunksize=180000):
                    chunks.append(c[c.budget.isin([1,2])&c.policy.isin({a for pair in CONTRASTS for a in pair})])
            df=pd.concat(chunks).pivot(index=['row_id','block','budget'],columns='policy',values='error_m').sort_index()
            assert not df.isna().any().any();allseed.append(df)
        assert all(t.index.equals(allseed[0].index) and t.columns.equals(allseed[0].columns) for t in allseed)
        avg=sum(allseed)/len(SEEDS)
        rng=np.random.default_rng(20261228)
        for budget in (1,2):
            x=avg.xs(budget,level='budget');blocks=x.index.get_level_values('block').to_numpy();_,inv=np.unique(blocks,return_inverse=True);counts=np.bincount(inv);samples=rng.integers(len(counts),size=(10000,len(counts)))
            for a,b in CONTRASTS:
                delta=x[a]-x[b];tot=np.bincount(inv,weights=delta.to_numpy());dist=tot[samples].sum(1)/counts[samples].sum(1);lo,hi=np.quantile(dist,[.025,.975]);out.append(dict(mode=mode,protocol=proto,fault='nominal',budget=budget,contrast=f'{a}-{b}',mean_delta_m=delta.mean(),ci95_low_m=lo,ci95_high_m=hi,blocks=len(counts),seeds=len(SEEDS),resamples=10000))
    return out
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--adaptive',type=Path,required=True);p.add_argument('--fixed',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('paired_v05.csv'));a=p.parse_args();pd.DataFrame(compute(a.adaptive,'adaptive')+compute(a.fixed,'fixed')).to_csv(a.output,index=False)
