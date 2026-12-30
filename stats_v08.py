#!/usr/bin/env python3
"""Matched cap-two inference on ZIP predictions. Seeds share records; bootstrap blocks, not seed/record replicas."""
import argparse, re, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

CONTRASTS=[('compact_vdn','individual_q'),('resilient_vdn','resilient_individual'),('resilient_vdn','compact_vdn'),('validation_guard','dispersion'),('compact_vdn','dispersion'),('validation_guard','compact_vdn')]
STRUCTURAL=[('cooperative_vdn','coordinated_iql'),('compact_frozen_vdn','cooperative_vdn'),('compact_vdn','compact_frozen_vdn'),('independent_q','round_robin_dispersion')]
def holm(p):
    p=np.asarray(p,float);i=np.argsort(p);out=np.empty(len(p));out[i]=np.minimum(1,np.maximum.accumulate(p[i]*(len(p)-np.arange(len(p)))));return out
def inference(s,n,rng,B=10000,R=50000):
    s=np.asarray(s,float);n=np.asarray(n,float);k=len(n);obs=s.sum()/n.sum()
    sampled=rng.integers(0,k,(B,k));v=s[sampled].sum(1)/n[sampled].sum(1)
    lo,hi=np.quantile(v,[.025,.975])
    # Cluster sign randomization, exact for <=16 blocks; conditional sign symmetry.
    count=0;total=2**k if k<=16 else R
    for start in range(0,total,2048):
        size=min(2048,total-start)
        signs=2*((np.arange(start,start+size,dtype=np.uint64)[:,None]>>np.arange(k,dtype=np.uint64))&1).astype(float)-1 if k<=16 else rng.choice([-1.,1.],size=(size,k))
        count+=int(np.sum(np.abs(signs@s)>=abs(s.sum())-1e-8))
    return obs,lo,hi,count/total if k<=16 else (count+1)/(total+1)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archives',nargs='+');p.add_argument('--output',required=True);p.add_argument('--bootstrap',type=int,default=10000);p.add_argument('--randomizations',type=int,default=50000);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);results=[];audits=[];blocks=[];metrics=[]
    for path in a.archives:
      campaign=Path(path).stem
      with zipfile.ZipFile(path) as z:
        names=z.namelist();mname=next(n for n in names if n.count('/')==1 and n.endswith('/metrics.csv'));m=pd.read_csv(z.open(mname));m.insert(0,'campaign',campaign);metrics.append(m)
        cells={}
        fixed=bool((m.byte_cap==0).all())
        if m.byte_cap.nunique()!=1:raise ValueError(f'Mixed byte caps: {campaign}')
        for name in names:
          match=re.search(r'/pred_(\w+)_(\d+)_(\w+)\.csv\.gz$',name)
          if match:
            pr,seed,fault=match.groups();cells.setdefault((pr,fault),[]).append((int(seed),name))
        expected=set(map(tuple,m[m.budget.eq(2)][['protocol','fault']].drop_duplicates().to_numpy()))
        if set(cells)!=expected:raise ValueError(f'Prediction cells differ from metrics: {campaign}')
        for (pr,fault),files in sorted(cells.items()):
          bids=None;acc=None;seed_ids=[];methods=None
          for seed,name in sorted(files):
            d=pd.read_csv(z.open(name),compression='gzip',usecols=['row_id','block','policy','budget','error_m','application_bytes'])
            d=d[d.budget.eq(2)]
            wide=d.pivot(index=['row_id','block'],columns='policy',values=['error_m','application_bytes']).sort_index()
            if wide.isna().any().any():raise ValueError(f'Unmatched methods: {name}')
            check=m[(m.protocol==pr)&(m.fault==fault)&(m.seed==seed)&(m.budget==2)].set_index('policy')
            for method in wide['error_m']:
              if len(wide)!=check.loc[method,'n'] or not np.isclose(wide['error_m'][method].mean(),check.loc[method,'mean_m'],atol=.002) or not np.isclose(wide['application_bytes'][method].mean(),check.loc[method,'mean_application_bytes'],atol=.002):
                raise ValueError(f'Prediction/metric reconciliation failed: {name} {method}')
            if bids is None:bids=wide.index;methods=wide.columns;acc=wide.to_numpy(float)
            else:
              if not bids.equals(wide.index) or not methods.equals(wide.columns):raise ValueError(f'Inconsistent membership: {name}')
              acc+=wide.to_numpy(float)
            seed_ids.append(seed)
          if sorted(seed_ids)!=sorted(m.seed.unique().tolist()):raise ValueError(f'Missing seed: {campaign} {pr} {fault}')
          wide=pd.DataFrame(acc/len(seed_ids),index=bids,columns=methods);n=wide.groupby(level='block').size()
          contrast_list=CONTRASTS+STRUCTURAL+[(v,'validation_guard') for v in wide['error_m'].columns if v.startswith('guard_')]+[(v,'dispersion') for v in wide['error_m'].columns if v.startswith('guard_')]
          for x,y in contrast_list:
            if x not in wide['error_m'] or y not in wide['error_m']:continue
            de=wide['error_m'][x]-wide['error_m'][y];db=wide['application_bytes'][x]-wide['application_bytes'][y];dobj=de+5*db
            agg=pd.DataFrame({'error':de,'bytes':db,'obj':dobj}).groupby(level='block').sum()
            rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{campaign}/{pr}/{fault}/{x}/{y}'.encode()).digest()[:8],'little'))
            e,l,h,pv=inference(agg.error,n,rng,a.bootstrap,a.randomizations)
            ob,ol,oh,op=(e,l,h,pv) if np.all(db==0) else inference(agg.obj,n,rng,a.bootstrap,a.randomizations)
            family=('ablation_'+('fixed' if fixed else 'adaptive') if x.startswith('guard_') else 'structural_'+('fixed' if fixed else 'adaptive') if (x,y) in STRUCTURAL else 'fixed_nominal' if fixed and fault=='nominal' else 'fixed_stress' if fixed else 'adaptive')
            results.append(dict(campaign=campaign,protocol=pr,fault=fault,contrast=x+'-'+y,family=family,seeds=len(seed_ids),rows=len(wide),blocks=len(n),delta_m=e,ci_low=l,ci_high=h,p=pv,delta_bytes=db.mean(),delta_objective=ob,obj_ci_low=ol,obj_ci_high=oh,obj_p=op))
            for block,row in agg.iterrows():blocks.append(dict(campaign=campaign,protocol=pr,fault=fault,contrast=x+'-'+y,block=block,n=n.loc[block],error_sum=row.error,bytes_sum=row.bytes,objective_sum=row.obj))
          audits.append(dict(campaign=campaign,protocol=pr,fault=fault,rows=len(wide),blocks=len(n),seeds=len(seed_ids),policies=len(wide['error_m'].columns)))
          print(campaign,pr,fault,len(wide),len(n),flush=True)
    r=pd.DataFrame(results)
    for family,i in r.groupby('family').groups.items():
      r.loc[i,'p_holm']=holm(r.loc[i,'p']);r.loc[i,'obj_p_holm']=holm(r.loc[i,'obj_p'])
    r.to_csv(out/'paired_inference.csv',index=False);pd.DataFrame(audits).to_csv(out/'prediction_audit.csv',index=False);pd.DataFrame(blocks).to_csv(out/'paired_block_sums.csv',index=False)
    m=pd.concat(metrics,ignore_index=True);m.to_csv(out/'metrics_all.csv',index=False)
    s=m.groupby(['campaign','protocol','fault','policy','budget','byte_cap'],as_index=False).agg(mean_m=('mean_m','mean'),p95_m=('p95_m','mean'),mean_bytes=('mean_application_bytes','mean'),mean_queries=('mean_queries','mean'),gate_cooperative_pct=('gate_cooperative_pct','mean'),seed_sd=('mean_m','std'),seeds=('seed','nunique'))
    s['objective']=s.mean_m+5*s.mean_bytes;s.to_csv(out/'summary_all.csv',index=False)
if __name__=='__main__':main()
