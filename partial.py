#!/usr/bin/env python3
"""V0.2-partial exploratory partial-fingerprint estimator and acquisition baselines.
No Q-learning/MARL claims. Fixed V0.2 memberships, no test-based fitting.
"""
import argparse, copy, json, os, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, scipy
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
import main as core

POLICIES=('random','support','dispersion','adaptive','full_forward')
FAULTS=('nominal','drop30','top_gateway')

def encode(z, sf, acquired):
    return np.column_stack((np.where(acquired,z,0),acquired,(sf-7)/5)).astype(np.float32)

def random_rank(mask,rng):
    return np.argsort(np.where(mask,rng.random(mask.shape),np.inf),axis=1,kind='stable')

def prefix(mask,order,k):
    if np.ndim(k)==0: k=np.full(len(mask),k)
    selected=np.zeros_like(mask); rows=np.arange(len(mask))[:,None]
    selected[rows,order]=np.arange(mask.shape[1])[None,:]<np.asarray(k)[:,None]
    return selected & mask

def bytes_select(candidates,k):
    # Illustrative application payload ledger, not LoRaWAN airtime/physical signaling.
    return 8+2*np.asarray(candidates)+10*np.asarray(k)+2

def bytes_forward(k): return 8+4*np.asarray(k)

def fixed_splits(d,root,name):
    s=pd.read_csv(root/f'split_{name}.csv.gz')
    if not np.array_equal(s.row_id.to_numpy(),d['rowid']): raise ValueError('Frozen split row IDs do not match cleaned records')
    if not set(s.split)<= {'train','validation','test','purge'}: raise ValueError('Unexpected split labels')
    tr,va,te=[np.flatnonzero(s.split.to_numpy()==p) for p in ('train','validation','test')]
    groups=s.spatial_tile.to_numpy() if name=='spatial' else d['day'].astype(str).to_numpy()
    return tr,va,te,groups

def split_val(va,groups,seed):
    labels=np.unique(groups[va]); rng=np.random.default_rng(seed); rng.shuffle(labels)
    if len(labels)<2: raise ValueError('Need at least two validation blocks')
    c=labels[:max(1,len(labels)//2)]; sel=np.isin(groups[va],c)
    return va[~sel],va[sel]

def train_estimator(z,sf,mask,xy,tr,tune,seed,epochs):
    rng=np.random.default_rng(seed); ym=xy[tr].mean(0); ys=np.maximum(xy[tr].std(0),1)
    model=MLPRegressor(hidden_layer_sizes=(128,64),activation='relu',solver='adam',alpha=1e-4,batch_size=512,learning_rate_init=.001,max_iter=1,random_state=seed)
    tune_order=random_rank(mask[tune],np.random.default_rng(20261228)); tune_masks=[prefix(mask[tune],tune_order,k) for k in (0,1,2,3,6)]
    tx=np.vstack([encode(z[tune],sf[tune],m) for m in tune_masks]); ty=np.tile(core.PROJ.inverse(xy[tune]),(len(tune_masks),1))
    best=None; history=[]
    for ep in range(1,epochs+1):
        # One independently uniform cardinality per training observation, with full fingerprint added each epoch.
        local_mask=mask[tr]; k=rng.integers(0,local_mask.sum(1)+1); a=prefix(local_mask,random_rank(local_mask,rng),k)
        X=np.vstack([encode(z[tr],sf[tr],a),encode(z[tr],sf[tr],local_mask)]); Y=np.tile((xy[tr]-ym)/ys,(2,1))
        model.partial_fit(X,Y)
        if ep==1 or ep%5==0 or ep==epochs:
            loss=core.haversine(ty,core.PROJ.inverse(model.predict(tx)*ys+ym)).mean()
            history.append({'epoch':ep,'validation_mean_m':float(loss)})
            if best is None or loss<best[0]: best=(loss,ep,copy.deepcopy(model))
    _,ep,model=best
    def predict(z,sf,a): return core.PROJ.inverse(model.predict(encode(z,sf,a))*ys+ym)
    return predict,ep,history

def gateway_scores(mask,xy,tr):
    # Train-only spatial dispersion; rare gateways shrink towards training-global spread.
    origin=xy[tr].mean(0); global_var=np.mean(np.sum((xy[tr]-origin)**2,axis=1)); support=mask[tr].sum(0)
    var=np.full(mask.shape[1],global_var)
    for g,n in enumerate(support):
        pts=xy[tr][mask[tr,g]]
        if n: var[g]=(np.sum((pts-pts.mean(0))**2)+50*global_var)/(n+50)
    return support,var

def ordered(mask,method,rng,support,var):
    if method=='random': return random_rank(mask,rng)
    score=-support if method=='support' else var
    return np.argsort(np.where(mask,score[None,:],np.inf),axis=1,kind='stable')

def fault_mask(m,fault,seed,support):
    if fault=='nominal':return m.copy()
    out=m.copy()
    if fault=='drop30': out &= np.random.default_rng(seed).random(m.shape)>=.3
    elif fault=='top_gateway':out[:,np.argmax(support)]=False
    else: raise ValueError(fault)
    return out

def calibrate(predict,z,sf,mask,y,idx,support,var):
    # Calibration rows are disjoint from epoch-selection rows; nominal dispersion order only.
    av=mask[idx]; order=ordered(av,'dispersion',None,support,var); records=[]
    for k in range(7):
        a=prefix(av,order,k); e=core.haversine(y[idx],predict(z[idx],sf[idx],a)); n=a.sum(1)
        # Use exact acquired cardinality; avoid duplicate saturated states by retaining n==k.
        for f in range(7,13):
            v=e[(n==k)&(sf[idx]==f)]
            if len(v): records.append((k,f,v))
    table={}; lengths={}
    for k in range(7):
        vs=[v for n,f,v in records if n==k]; pooled=np.concatenate(vs) if vs else np.array([])
        for f in range(7,13):
            v=next((v for n,ff,v in records if n==k and ff==f),np.array([]))
            use=v if len(v)>=100 else pooled
            table[k,f]=float(np.quantile(use,.9)) if len(use)>=100 else float('inf')
            lengths[k,f]=int(len(use))
    return table,lengths

def adaptive_prefix(av,order,sf,budget,q,threshold):
    # Only public SF, already acquired count and calibration table; no true GPS/error or unqueried RSSI.
    k=np.zeros(len(av),dtype=int); cap=np.minimum(av.sum(1),budget)
    for _ in range(budget):
        u=np.array([q[int(n),int(f)] for n,f in zip(k,sf)])
        k+=((k<cap)&(u>threshold))
    return prefix(av,order,k)

def evaluate(predict,z,sf,mask,y,te,groups,support,var,q,args,seed,protocol,out):
    rows=[]; paired=[]; strat=[]; preds=[]
    for fault in args.faults:
        av=fault_mask(mask[te],fault,args.fault_seed,support); nc=av.sum(1)
        rng=np.random.default_rng(args.fault_seed+seed); orders={m:ordered(av,m,rng,support,var) for m in ('random','support','dispersion')}
        err={}
        todo=[(p,b) for b in args.budgets for p in POLICIES[:-1]]+[('full_forward',-1)]
        for method,budget in todo:
            tic=time.perf_counter()
            if method=='full_forward': a=av.copy()
            elif method=='adaptive':a=adaptive_prefix(av,orders['dispersion'],sf[te],budget,q,args.stop_m)
            else:a=prefix(av,orders[method],budget)
            k=a.sum(1); assert (a<=av).all() and (budget<0 or (k<=budget).all())
            p=predict(z[te],sf[te],a); elapsed=time.perf_counter()-tic
            e=core.haversine(y[te],p); cost=bytes_forward(k) if method=='full_forward' else bytes_select(nc,k)
            lo,hi,blocks=core.bootstrap_mean(e,groups[te],args.bootstrap,20261228)
            empirical_q=np.array([q[int(n),int(f)] for n,f in zip(k,sf[te])]); finite=np.isfinite(empirical_q)
            rec=dict(protocol=protocol,seed=seed,fault=fault,policy=method,budget=budget,**core.metrics(e),mean_ci_low_m=lo,mean_ci_high_m=hi,blocks=blocks,mean_queries=float(k.mean()),mean_application_bytes=float(cost.mean()),no_evidence_pct=float(100*np.mean(k==0)),all_available_seen_pct=float(100*np.mean(k==nc)),calibration_available_pct=float(100*finite.mean()),q90_coverage_pct=float(100*np.mean(e[finite]<=empirical_q[finite])) if finite.any() else np.nan,eval_s=elapsed)
            rows.append(rec); err[method,budget]=e
            for key,vals in [('SF',sf[te]),('available',nc)]:
                for level in np.unique(vals):
                    ix=vals==level;strat.append(dict(protocol=protocol,seed=seed,fault=fault,policy=method,budget=budget,stratifier=key,stratum=int(level),**core.metrics(e[ix])))
            if args.save_predictions: preds.append(pd.DataFrame(dict(row_id=d_global['rowid'][te],block=groups[te],fault=fault,policy=method,budget=budget,acquired=k,available=nc,application_bytes=cost,error_m=e,latitude_pred=p[:,0],longitude_pred=p[:,1])))
        for b in args.budgets:
            for method in ('support','dispersion','adaptive'):
                delta=err[method,b]-err['random',b]; lo,hi,nb=core.bootstrap_mean(delta,groups[te],args.bootstrap,20261228)
                paired.append(dict(protocol=protocol,seed=seed,fault=fault,budget=b,contrast=f'{method}-random',mean_delta_m=float(delta.mean()),ci95_low_m=lo,ci95_high_m=hi,blocks=nb))
    if preds: pd.concat(preds,ignore_index=True).to_csv(out/f'pred_{protocol}_{seed}.csv.gz',index=False)
    return rows,paired,strat

def parse():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',default='data/lorawan_dataset_antwerp.csv');p.add_argument('--splits',default='reference_splits');p.add_argument('--output',default='results/v02_partial');p.add_argument('--protocols',nargs='+',choices=['temporal','spatial','random'],default=['temporal','spatial']);p.add_argument('--seeds',nargs='+',type=int,default=[42,123,321,777,999]);p.add_argument('--epochs',type=int,default=30);p.add_argument('--workers',type=int,default=20,help='BLAS thread upper bound; no independent process claim');p.add_argument('--bootstrap',type=int,default=1000);p.add_argument('--budgets',nargs='+',type=int,default=[0,1,2,3,6]);p.add_argument('--faults',nargs='+',choices=FAULTS,default=list(FAULTS));p.add_argument('--fault-seed',type=int,default=20261228);p.add_argument('--stop-m',type=float,default=1000);p.add_argument('--save-predictions',action='store_true');return p.parse_args()

def main():
    global d_global
    args=parse();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError('Use empty output directory')
    if not (args.epochs>=1 and args.workers>=1 and args.bootstrap>=100 and all(0<=b<=6 for b in args.budgets) and args.stop_m>0): raise ValueError('Invalid configuration')
    d_global=d=core.get_data(args.data,out,5,False);mask=d['mask'];sf=d['sf'];xy=d['xy'];y=d['y']; rows=[];pairs=[];strat=[];meta=[];cal=[];hist=[]
    core.js(out/'manifest.json',dict(version='V0.2-partial',status='running',args=vars(args),data_sha256=core.digest(args.data),python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))
    with threadpool_limits(limits=min(args.workers,4)):
      for protocol in args.protocols:
        tr,va,te,groups=fixed_splits(d,Path(args.splits),protocol);tune,calib=split_val(va,groups,20261228);f=core.Features().fit(d,tr);z=np.nan_to_num(np.clip((d['raw']-f.lower)/f.scale,0,1)); support,var=gateway_scores(mask,xy,tr)
        pd.DataFrame(dict(gateway=core.COLS,train_support=support,shrunken_dispersion_m2=var)).to_csv(out/f'gateway_scores_{protocol}.csv',index=False)
        pd.DataFrame(dict(row_id=d['rowid'][np.r_[tune,calib]],role=['epoch_selection']*len(tune)+['calibration']*len(calib))).to_csv(out/f'validation_roles_{protocol}.csv.gz',index=False)
        for seed in args.seeds:
          tic=time.perf_counter();predict,ep,history=train_estimator(z,sf,mask,xy,tr,tune,seed,args.epochs); fit=time.perf_counter()-tic
          q,counts=calibrate(predict,z,sf,mask,y,calib,support,var)
          meta.append(dict(protocol=protocol,seed=seed,selected_epoch=ep,fit_s=fit,train_n=len(tr),tune_n=len(tune),calibration_n=len(calib),test_n=len(te),rssi_p01=f.lower,rssi_p99=f.upper,top_gateway=core.COLS[np.argmax(support)]))
          for (n,s),v in q.items():cal.append(dict(protocol=protocol,seed=seed,n=n,SF=s,q90_m=v if np.isfinite(v) else np.nan,calibration_n=counts[n,s]))
          hist.extend(dict(protocol=protocol,seed=seed,**h) for h in history)
          a,b,c=evaluate(predict,z,sf,mask,y,te,groups,support,var,q,args,seed,protocol,out);rows+=a;pairs+=b;strat+=c
          for file,data in [('metrics',rows),('paired',pairs),('stratified',strat),('training',meta),('calibration',cal),('tuning',hist)]:pd.DataFrame(data).to_csv(out/f'{file}.csv',index=False)
          print(protocol,seed,'epoch',ep,'complete',flush=True)
    df=pd.DataFrame(rows); keys=['protocol','fault','policy','budget'];summary=df.groupby(keys).agg(mean_m=('mean_m','mean'),median_m=('median_m','mean'),p95_m=('p95_m','mean'),seed_sd_mean=('mean_m','std'),queries=('mean_queries','mean'),application_bytes=('mean_application_bytes','mean'),no_evidence_pct=('no_evidence_pct','mean'),seeds=('seed','nunique')).reset_index();summary.to_csv(out/'summary.csv',index=False)
    for (protocol,fault),s in summary.groupby(['protocol','fault']):
        fig,ax=plt.subplots(figsize=(7,4.2))
        for policy,v in s.groupby('policy'):
            v=v.sort_values('application_bytes');ax.plot(v.application_bytes,v.mean_m,marker='o',label=policy)
        ax.set(xlabel='Mean modeled application payload (bytes)',ylabel='Mean geodesic error (m)',title=f'{protocol} / {fault}');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/f'frontier_{protocol}_{fault}.pdf');plt.close(fig)
    manifest=json.loads((out/'manifest.json').read_text());manifest['status']='completed';core.js(out/'manifest.json',manifest)
if __name__=='__main__':main()
