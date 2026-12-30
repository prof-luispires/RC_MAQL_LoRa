"""V0.7 directional split, held-out RSSI stress and validation-only policy gate."""
import numpy as np
import pandas as pd
import main as core

PROTOCOLS=('temporal','spatial','east','west')
STRESS=('bias_minus6','bias_plus6','noise6','compound')
KNOWN=('nominal','drop30','top_gateway')
EXPERTS=('dispersion','compact_vdn','resilient_vdn')
MIN_ROWS=100
MIN_BLOCKS=3
MARGIN_M=10.

def directional_split(d,direction,guard=100.):
    # Split membership only uses reference coordinates, never a policy input.
    x=d['xy'][:,0] * (1 if direction=='east' else -1)
    if direction not in ('east','west'): raise ValueError(direction)
    a,b=np.quantile(x,[.60,.80])
    tr=np.flatnonzero(x<a-guard)
    va=np.flatnonzero((x>=a)&(x<b-guard))
    te=np.flatnonzero(x>=b)
    groups=core.tiles(d['xy'],500)
    assert min(len(tr),len(va),len(te))>0
    assert min(len(np.unique(groups[i])) for i in [tr,va,te])>=2
    assert x[va].min()-x[tr].max()>=guard and x[te].min()-x[va].max()>=guard
    return tr,va,te,groups,dict(direction=direction,axis='signed_projected_easting',train_validation_cut_m=a,validation_test_cut_m=b,guard_m=guard)

def stress_input(raw,mask,normalizer,fault,seed):
    """Apply RSSI perturbations in dB, after split and before train-fitted scaling.
    Never fabricate a previously missing measurement. Availability is passed separately.
    """
    raw=np.asarray(raw);mask=np.asarray(mask)
    shift={'bias_minus6':-6.,'bias_plus6':6.,'compound':-6.}.get(fault,0.)
    sigma=6. if fault in ('noise6','compound') else 0.
    obs=raw+shift
    if sigma:obs=obs+np.random.default_rng(seed+239).normal(0,sigma,raw.shape)
    val=(obs-normalizer.lower)/normalizer.scale
    valid=val[mask]
    clip_pct=float(100*np.mean((valid<0)|(valid>1))) if len(valid) else 0.
    z=np.where(mask,np.clip(val,0,1),0).astype(np.float32)
    return z,clip_pct

def context(rep,idx,agents):
    # Available candidate IDs/count, SF and number of groups represented; no GPS/RSSI.
    groups=np.stack([(rep.valid[idx]&(rep.group[idx]==a)).any(1) for a in range(agents)],axis=1).sum(1)
    return np.column_stack((rep.sf[idx]+7,rep.n[idx],groups)).astype(int)

# One-at-a-time ablations. The RL reward remains unchanged.
GATE_ABLATIONS={
    'guard_m0':dict(margin=0.),
    'guard_m25':dict(margin=25.),
    'guard_m50':dict(margin=50.),
    'guard_n50':dict(min_rows=50),
    'guard_n250':dict(min_rows=250),
    'guard_l0':dict(gate_lambda=0.),
    'guard_l10':dict(gate_lambda=10.),
    'guard_l20':dict(gate_lambda=20.),
    'guard_compact_only':dict(experts=('dispersion','compact_vdn')),
    'guard_resilient_only':dict(experts=('dispersion','resilient_vdn')),
    'guard_b5':dict(min_blocks=5),
}
def fit_gate(records,lambda_cost,min_rows=MIN_ROWS,min_blocks=MIN_BLOCKS,margin=MARGIN_M,experts=EXPERTS):
    """records = validation-only per-row costs, errors, scenario and context.
    Compare each expert to dispersion on the same row/scenario. Mean
    error + lambda * bytes, with predeclared min support and 10-m margin.
    Multiple scenario observations may repeat a validation row.
    """
    d=records.copy()
    for m in EXPERTS: d[m+'_obj']=d[m+'_error']+lambda_cost*d[m+'_bytes']
    keys=['budget','sf','available','groups']
    rows=[]
    for k,g in d.groupby(keys,sort=True):
        nrows=g.row_id.nunique(); nblocks=g.block.nunique()
        deltas={m:float((g[m+'_obj']-g['dispersion_obj']).mean()) for m in EXPERTS}
        m=min(experts,key=lambda x:deltas[x])
        chosen=m if nrows>=min_rows and nblocks>=min_blocks and deltas[m]<=-margin else 'dispersion'
        rows.append(dict(zip(keys,map(int,k)),n_distinct_rows=int(nrows),n_blocks=int(nblocks),n_scenario_rows=len(g),chosen=chosen,compact_delta=deltas['compact_vdn'],resilient_delta=deltas['resilient_vdn']))
    return pd.DataFrame(rows)

def fit_gate_variants(records,lambda_cost):
    variants={}
    for name,options in GATE_ABLATIONS.items():
        settings=dict(options);cost=settings.pop('gate_lambda',lambda_cost)
        variants[name]=fit_gate(records,cost,**settings)
    return variants

def gate_choices(rep,idx,budget,agents,gate):
    ctx=context(rep,idx,agents)
    tbl={(int(r.budget),int(r.sf),int(r.available),int(r.groups)):r.chosen for r in gate.itertuples()}
    return np.array([tbl.get((int(budget),*map(int,row)),'dispersion') for row in ctx],dtype='U24')

def evaluate_gate(rep,idx,budget,agents,gate,run):
    """run(method, subset_indices) simulates only selected policy for each record."""
    choice=gate_choices(rep,idx,budget,agents,gate)
    result={}
    for m in EXPERTS:
        subset=np.flatnonzero(choice==m)
        if not len(subset):continue
        outcome=run(m,idx[subset])
        for k,v in outcome.items():
            if np.ndim(v)==0:continue
            if k not in result:result[k]=np.empty(len(idx),dtype=np.asarray(v).dtype)
            result[k][subset]=v
    result['gate_cooperative']=choice!='dispersion'
    result['gate_compact']=choice=='compact_vdn'
    result['gate_resilient']=choice=='resilient_vdn'
    return result
