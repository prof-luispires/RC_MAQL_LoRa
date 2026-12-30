#!/usr/bin/env python3
"""Recompute paired MLP-WKNN block CIs from the user's expanded V0.2 predictions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser(description=__doc__);p.add_argument('predictions',type=Path);p.add_argument('--output',type=Path,default=Path('paired_v02.csv'));args=p.parse_args();rows=[]
for prot in ('temporal','spatial','random'):
    files=sorted(args.predictions.glob(f'{prot}_*.gz'))
    if len(files)!=5: raise ValueError(f'Expected five seeds for {prot}; got {len(files)}')
    x=[pd.read_csv(f,usecols=['row_id','bootstrap_block','MLP_error_m','WKNN_error_m']).set_index('row_id').sort_index() for f in files]
    for t in x[1:]:
        if not t.index.equals(x[0].index) or not t.bootstrap_block.equals(x[0].bootstrap_block):raise ValueError('Mismatched paired records or block identifiers')
    delta=np.mean([t.MLP_error_m-t.WKNN_error_m for t in x],axis=0);_,inv=np.unique(x[0].bootstrap_block.to_numpy(),return_inverse=True);count=np.bincount(inv);sums=np.bincount(inv,weights=delta);rng=np.random.default_rng(20261228);i=rng.integers(len(count),size=(10000,len(count)));dist=sums[i].sum(1)/count[i].sum(1);lo,hi=np.quantile(dist,[.025,.975]);rows.append(dict(protocol=prot,contrast='MLP-WKNN',mean_delta_m=delta.mean(),ci95_low_m=lo,ci95_high_m=hi,blocks=len(count),seeds=len(files),resamples=10000))
pd.DataFrame(rows).to_csv(args.output,index=False)
