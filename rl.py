#!/usr/bin/env python3
"""RC-MAQL-LoRa V0.6 resilient compact coordination with masked value decomposition.
V0.3/V0.4 retained; joint feasible action maximization and shared TD for VDN.
"""
import argparse, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, scipy
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
import main as core
import partial as base
import generalization as gen

STOP=68; W=6; BITS=(1<<np.arange(W)).astype(np.int32)
POPC=np.array([i.bit_count() for i in range(1<<W)],dtype=np.int8)
NS=6*7*7*5*7*4; NA=69
JOINT=('cooperative_vdn','coordinated_iql','compact_frozen_vdn','compact_vdn','resilient_vdn')
COMPACT=('compact_frozen_vdn','compact_vdn','resilient_vdn')
ROBUST=('resilient_vdn','resilient_individual')
FAULTS=(*base.FAULTS,'group_outage','drop50',*gen.STRESS)

def fault_mask(m,fault,seed,support,group):
    if fault in ('bias_minus6','bias_plus6','noise6'):return m.copy()
    if fault in ('drop50','compound'): return m & (np.random.default_rng(seed).random(m.shape)>=.5)
    if fault=='group_outage':
        out=m.copy()
        # Entire group with greatest aggregate train support; labels are not consulted.
        target=int(np.argmax(np.bincount(group,weights=support)))
        out[:,group==target]=False
        return out
    return base.fault_mask(m,fault,seed,support)


def groups_from_support(support,n):
    """Fixed disjoint groups, roughly balanced train-only reception counts."""
    load=np.zeros(n,dtype=np.int64); size=np.zeros(n,dtype=np.int64); g=np.empty(len(support),dtype=int)
    for i in np.argsort(-support,kind='stable'):
        a=min(range(n),key=lambda j:(load[j],size[j],j));g[i]=a;load[a]+=support[i];size[a]+=1
    return g

class Replay:
    def __init__(self,z,sf,availability,y,predict,group):
        n=len(sf); self.n=availability.sum(1).astype(int); assert self.n.max(initial=0)<=W
        self.ids=np.argsort(~availability,axis=1,kind='stable')[:,:W]; self.valid=np.arange(W)[None,:]<self.n[:,None]
        self.ids=np.where(self.valid,self.ids,STOP);self.group=np.where(self.valid,group[np.minimum(self.ids,67)],-1)
        self.sf=np.asarray(sf,dtype=int)-7;self.full=(1<<self.n)-1;self.err=np.full((n,64),np.nan,dtype=np.float32);self.strength=np.zeros((n,64),dtype=np.int8)
        # Only the environment prepares hidden outcomes. Policy accesses observed strength bin, not errors.
        intensity=np.where(self.valid,z[np.arange(n)[:,None],np.minimum(self.ids,67)],0)
        for s in range(64):
            idx=np.flatnonzero((s&self.full)==s)
            if not len(idx):continue
            use=(BITS&s)!=0;a=np.zeros((len(idx),68),dtype=bool)
            if use.any(): a[np.arange(len(idx))[:,None],self.ids[idx][:,use]]=True
            p=predict(z[idx],sf[idx],a);self.err[idx,s]=core.haversine(y[idx],p)
            if use.any():self.strength[idx,s]=1+np.minimum(3,(intensity[idx][:,use].max(1)*4).astype(int))
        assert np.isfinite(self.err[np.arange(n),self.full]).all()

def encode_state(sf,k,remaining,strength,local_count,residual,byte_cap):
    # Acquired RSSI only; bin 0 means no evidence, 1..4 observed strength.
    b=np.zeros_like(k) if byte_cap==0 else np.minimum(3,np.maximum(0,residual)//16)
    return (((((sf*7+k)*7+remaining)*5+strength)*7+local_count)*4+b).astype(int)

class QTables:
    def __init__(self,agents):
        self.q=np.zeros((agents,NS,NA),np.float32);self.visits=np.zeros((agents,NS,NA),np.uint32)
    def update(self,agent,states,actions,targets,alpha):
        # Batch-synchronous TD: average targets of identical table cells, then alpha step.
        if not len(states):return
        key=states*NA+actions;unique,inv=np.unique(key,return_inverse=True);cnt=np.bincount(inv);mean=np.bincount(inv,weights=targets)/cnt
        q=self.q[agent].reshape(-1);v=self.visits[agent].reshape(-1);q[unique]+=alpha*(mean-q[unique]);v[unique]+=cnt.astype(np.uint32)
    def save(self,path):np.savez_compressed(path,q=self.q,visits=self.visits)

def select(q,states,ids,possible,rng,eps,train,allow_stop=True):
    # PASS/STOP is appended, even when acquisition actions are available.
    actions=np.column_stack((ids,np.full(len(ids),STOP))); allowed=np.column_stack((possible,np.full(len(ids),allow_stop,bool)))
    vals=np.where(allowed,q[states[:,None],actions],-np.inf)
    if train:
        # Uniform tie-break and epsilon exploration among admissible choices.
        ties=allowed&(vals==vals.max(1,keepdims=True)); greedy=np.argmax(np.where(ties,rng.random(ties.shape),-1),axis=1)
        explore=np.argmax(np.where(allowed,rng.random(allowed.shape),-1),axis=1);pick=np.where(rng.random(len(ids))<eps,explore,greedy)
    else:
        # Conservative STOP/PASS tie-break; remaining ties resolved by gateway index.
        pick=np.argmax(vals,axis=1);pick=np.where(vals[:,-1]>=vals.max(1),W,pick)
    return pick,actions[np.arange(len(ids)),pick]

def max_q(q,states,ids,possible,allow_stop=True):
    a=np.column_stack((ids,np.full(len(ids),STOP)));valid=np.column_stack((possible,np.full(len(ids),allow_stop,bool)))
    return np.max(np.where(valid,q[states[:,None],a],-np.inf),axis=1)

def joint_scores(tables,states,ids,local,eligible,allow_stop=True):
    """Sum local utilities for feasible joint actions: all-pass or exactly one query.
    Inactive agents do not contribute. The score for a grant replaces its owner's PASS
    with the selected local utility; no hidden RSSI or GPS is included.
    """
    agents,n,_=local.shape
    passvals=np.stack([tables.q[a,states[a],STOP] for a in range(agents)])
    baseline=np.sum(np.where(eligible,passvals,0),axis=0)
    q=np.full((n,W),-np.inf,dtype=np.float32)
    for a in range(agents):
        val=tables.q[a,states[a,:,None],ids]
        score=baseline[:,None]+val-passvals[a,:,None]
        q=np.where(local[a],score,q)
    return np.column_stack((q,baseline if allow_stop else np.full(n,-np.inf)))

def joint_select(scores,rng,eps,train,allow_stop=True):
    allowed=np.isfinite(scores)
    if not allowed.any(1).all():raise ValueError('No feasible joint action')
    maximum=scores.max(1)
    if train:
        ties=allowed&(scores==maximum[:,None]);greedy=np.argmax(np.where(ties,rng.random(ties.shape),-1),axis=1)
        explore=np.argmax(np.where(allowed,rng.random(allowed.shape),-1),axis=1)
        return np.where(rng.random(len(scores))<eps,explore,greedy)
    pick=np.argmax(scores,axis=1)
    return np.where(allow_stop&(scores[:,-1]>=maximum),W,pick)

def joint_td_update(tables,states,local,eligible,active,ids,pick,reward,next_states,next_local,next_eligible,next_active,alpha,gamma,allow_stop):
    """One joint TD residual; local factors receive normalized semi-gradient credit.
    All targets are computed before table updates. Batch aggregation follows QTables.update.
    """
    ix=np.flatnonzero(active)
    if not len(ix):return 0.,0
    current=joint_scores(tables,states[:,ix],ids[ix],local[:,ix],eligible[:,ix],allow_stop)
    qtot=current[np.arange(len(ix)),pick[ix]]
    if not np.isfinite(qtot).all():raise ValueError('Infeasible chosen joint action')
    mx=np.zeros(len(ix));ok=next_active[ix]
    if ok.any():
        j=ix[ok];mx[ok]=joint_scores(tables,next_states[:,j],ids[j],next_local[:,j],next_eligible[:,j],allow_stop).max(1)
    delta=reward[ix]+gamma*mx-qtot;count=eligible[:,ix].sum(0);assert np.all(count>0)
    # Normalization makes the sum change by alpha*delta for a single unique transition.
    targets=[]
    for a in range(local.shape[0]):
        acc=eligible[a,ix]; j=ix[acc]
        if not len(j):continue
        grant=(pick[j]<W)&local[a,j,np.minimum(pick[j],W-1)]
        act=np.where(grant,ids[j,np.minimum(pick[j],W-1)],STOP);st=states[a,j]
        targets.append((a,st,act,tables.q[a,st,act]+delta[acc]/count[acc]))
    for a,st,act,targ in targets:tables.update(a,st,act,targ,alpha)
    return float(np.abs(delta).sum()),len(ix)

def simulate(rep,idx,budget,method,tables,group_count,dispersion,rng,args,train=False,eps=0,trace=False):
    """Batched one-message episodes. Simulated rewards are used only during training."""
    idx=np.asarray(idx);n=len(idx);b=np.broadcast_to(budget,(n,)).astype(int);sub=np.zeros(n,dtype=np.int32);k=np.zeros(n,int);r=np.arange(n)
    ids=rep.ids[idx];valid=rep.valid[idx];owner=rep.group[idx];sf=rep.sf[idx];avail=rep.n[idx];bytes_=10+2*avail;turns=np.zeros(n,int);proposals=np.zeros(n,int);alive=np.ones(n,bool);ptr=np.zeros(n,int);budget_exit=np.zeros(n,bool)
    joint=method in JOINT;distributed=joint or method in ('independent_q','round_robin_dispersion');compact=method in COMPACT;agents=group_count if distributed else 1
    isq=method in ('individual_q','independent_q','bandit','resilient_individual');total_reward=np.zeros(n);stop_count=np.zeros(n,bool);joint_abs_td=0.;joint_updates=0;allow_stop=not getattr(args,'fixed_length',False)
    if train and method in ('coordinated_iql','compact_frozen_vdn'):raise ValueError('Post-hoc IQL arbitration does not train a new policy')
    def observe(sub,k,cost,alive):
        rem=valid&((sub[:,None]&BITS)==0); local=np.stack([rem&(owner==a) if distributed else rem for a in range(agents)])
        eligible=local.any(2);active_agents=eligible.sum(0);overhead=4+4*active_agents if distributed and not compact else np.zeros(n,int)
        affordable=np.ones(n,bool) if args.byte_cap==0 else cost+overhead+10<=args.byte_cap
        active=alive&(k<b)&rem.any(1)&affordable; residual=np.full(n,0) if args.byte_cap==0 else args.byte_cap-cost
        states=np.stack([encode_state(sf,k,b-k,rep.strength[idx,sub],local[a].sum(1),residual,args.byte_cap) for a in range(agents)])
        return local,eligible,active,states,overhead,affordable
    if trace:
        first_bin=np.zeros(n,dtype=np.int8);first_group=np.full(n,-1,dtype=np.int8);second_group=np.full(n,-1,dtype=np.int8)
    for _ in range(W):
        local,eligible,active,states,overhead,afford=observe(sub,k,bytes_,alive);budget_exit|=alive&(k<b)&(k<avail)&~afford
        if not active.any():break
        if joint:
            j=np.flatnonzero(active);pick=np.full(n,W,int)
            scores=joint_scores(tables,states[:,j],ids[j],local[:,j],eligible[:,j],allow_stop)
            pick[j]=joint_select(scores,rng,eps,train,allow_stop)
            winner=np.maximum(0,owner[r,np.minimum(pick,W-1)]);query=active&(pick<W)
        else:
            proposed=np.full((agents,n),W,int);acts=np.full((agents,n),STOP,int)
            for a in range(agents):
                ix=np.flatnonzero(active&eligible[a]);
                if not len(ix):continue
                if isq:
                    pick,action=select(tables.q[a],states[a,ix],ids[ix],local[a,ix],rng,eps,train,not getattr(args,"fixed_length",False));proposed[a,ix]=pick;acts[a,ix]=action
                elif method=='random':proposed[a,ix]=np.argmax(np.where(local[a,ix],rng.random((len(ix),W)),-1),axis=1)
                elif method=='support':proposed[a,ix]=np.argmin(np.where(local[a,ix],dispersion[np.minimum(ids[ix],67)],np.inf),axis=1)
                else:proposed[a,ix]=np.argmin(np.where(local[a,ix],dispersion[np.minimum(ids[ix],67)],np.inf),axis=1)
            # Fixed rotating priority, not an optimization or learned mixing of Q-values.
            ranks=(np.arange(agents)[:,None]-ptr[None,:])%agents;winner=np.argmin(np.where(proposed<W,ranks,agents+1),axis=0);pick=proposed[winner,r];query=active&(pick<W)
        new=sub.copy();new[query]|=BITS[pick[query]];oldcost=bytes_.copy();bytes_+=np.where(active,overhead,0)+10*query;turns+=active;proposals+=np.where(active,eligible.sum(0),0) if distributed and not compact else 0
        if trace:
            first=query&(k==0);second=query&(k==1)
            first_bin[first]=rep.strength[idx[first],new[first]]
            first_group[first]=owner[r[first],pick[first]]
            second_group[second]=owner[r[second],pick[second]]
        stop_count|=active&~query;ptr=np.where(query,(winner+1)%agents,ptr);newk=k+query;newalive=active&query
        # All-pass means terminal. No further round after cap/exhaustion.
        if train:
            reward=(rep.err[idx,sub]-rep.err[idx,new]-args.lambda_m_per_byte*(bytes_-oldcost))/args.error_ref_m;total_reward+=reward
            nxt,ne,na,ns,_,_=observe(new,newk,bytes_,newalive)
            if joint:
                td,nu=joint_td_update(tables,states,local,eligible,active,ids,pick,reward,ns,nxt,ne,na,args.alpha,args.gamma,allow_stop);joint_abs_td+=td;joint_updates+=nu
            else:
                for a in range(agents):
                    ix=np.flatnonzero(active&eligible[a]);
                    if not len(ix):continue
                    continuation=np.zeros(len(ix));ok=na[ix]&ne[a,ix]
                    if ok.any() and method!='bandit':
                        j=ix[ok];continuation[ok]=max_q(tables.q[a],ns[a,j],ids[j],nxt[a,j],not getattr(args,"fixed_length",False))
                    tables.update(a,states[a,ix],acts[a,ix],reward[ix]+args.gamma*continuation,args.alpha)
        sub,k,alive=new,newk,newalive
    assert np.all((sub&rep.full[idx])==sub) and np.all(k<=b) and np.array_equal(k,POPC[sub])
    if args.byte_cap:assert np.all(bytes_<=args.byte_cap)
    result=dict(subset=sub,queries=k,bytes=bytes_,rounds=turns,proposals=proposals,stop=stop_count,byte_exit=budget_exit,error=rep.err[idx,sub],reward=total_reward,joint_abs_td=joint_abs_td,joint_updates=joint_updates)
    if trace:result.update(first_bin=first_bin,first_group=first_group,second_group=second_group)
    return result

def adaptive(rep,idx,b,dispersion,q,args):
    ids=rep.ids[idx];v=rep.valid[idx];sub=np.zeros(len(idx),int);k=np.zeros(len(idx),int);cost=10+2*rep.n[idx];order=np.argsort(np.where(v,dispersion[np.minimum(ids,67)],np.inf),axis=1,kind='stable');alive=np.ones(len(idx),bool)
    for j in range(b):
        u=np.array([q[int(n),int(f)+7] for n,f in zip(k,rep.sf[idx])]);ok=alive&(k<rep.n[idx])&(u>args.stop_m)&((cost+10<=args.byte_cap) if args.byte_cap else True)
        sub[ok]|=BITS[order[ok,j]];k+=ok;cost+=10*ok;alive=ok
    return dict(subset=sub,queries=k,bytes=cost,rounds=k,proposals=np.zeros(len(idx)),stop=k<np.minimum(b,rep.n[idx]),byte_exit=np.zeros(len(idx),bool),error=rep.err[idx,sub])

def train(rep,method,dispersion,args,seed,group_count,augmented=None):
    rng=np.random.default_rng(seed);schedule_rng=np.random.default_rng(seed+713) if method in ROBUST else rng;tab=QTables(group_count if method=='independent_q' or method in JOINT else 1);log=[];allids=np.arange(len(rep.n));bud=np.array([b for b in args.budgets if b>0]);assert len(bud)
    for ep in range(args.rl_epochs):
        eps=args.eps_start+(args.eps_end-args.eps_start)*ep/max(1,args.rl_epochs-1);order=schedule_rng.permutation(allids)[:args.train_limit or len(allids)]
        sums=[]; scenario_counts=np.zeros(3,int)
        for off in range(0,len(order),args.batch):
            ix=order[off:off+args.batch];b=schedule_rng.choice(bud,len(ix));f=int(schedule_rng.integers(3)) if method in ROBUST else 0; scenario_counts[f]+=len(ix); source=([rep,*augmented][f] if method in ROBUST else rep);out=simulate(source,ix,b,method,tab,group_count,dispersion,rng,args,True,eps);sums.append([len(ix),out['error'].sum(),out['reward'].sum(),out['queries'].sum(),out['joint_abs_td'],out['joint_updates']])
        n,e,r,k,td,nu=np.sum(sums,axis=0);log.append(dict(epoch=ep+1,epsilon=eps,episodes=int(n),mean_training_error_m=e/n,mean_reward=r/n,mean_queries=k/n,visited_cells=int(np.count_nonzero(tab.visits)),td_updates=int(tab.visits.sum()),joint_transitions=int(nu),mean_abs_joint_td=td/nu if nu else np.nan,nominal_episodes=int(scenario_counts[0]),drop30_episodes=int(scenario_counts[1]),top_gateway_episodes=int(scenario_counts[2])))
    return tab,log

def evaluation(rep,args,seed,protocol,fault,groups,rowids,support,dispersion,q,tables,out,gate=None,gate_variants=None):
    idx=np.arange(len(rep.n)); rows=[];pairs=[];preds=[];errors={};methods=['random','support','dispersion','adaptive','bandit','individual_q','round_robin_dispersion','independent_q','coordinated_iql','cooperative_vdn','compact_frozen_vdn','compact_vdn','resilient_individual','resilient_vdn'];
    if gate is not None:methods.append('validation_guard')
    if getattr(args,'focus',False):methods=[m for m in methods if m in ('dispersion','individual_q','cooperative_vdn','compact_vdn','resilient_individual','resilient_vdn','validation_guard')]
    if 'independent_q' in tables: tables={**tables,'coordinated_iql':tables['independent_q']}
    if 'cooperative_vdn' in tables: tables={**tables,'compact_frozen_vdn':tables['cooperative_vdn']}
    gate_variants=gate_variants or {}
    controls=['independent_q','coordinated_iql','compact_frozen_vdn','round_robin_dispersion'] if gate_variants and args.focus else []
    for method,b in [(m,b) for b in args.budgets for m in methods if m not in ('bandit','individual_q','independent_q','coordinated_iql','cooperative_vdn','compact_frozen_vdn','compact_vdn','resilient_individual','resilient_vdn') or m in tables]+[(m,2) for m in controls+list(gate_variants) if 2 in args.budgets]+[('full_forward',-1)]:
        tic=time.perf_counter()
        if method=='full_forward':
            k=rep.n.copy();x=dict(subset=rep.full,queries=k,bytes=8+4*k,rounds=np.zeros(len(k)),proposals=np.zeros(len(k)),stop=np.zeros(len(k),bool),byte_exit=np.zeros(len(k),bool),error=rep.err[idx,rep.full])
        elif method=='validation_guard' or method in gate_variants:
            chosen_gate=gate if method=='validation_guard' else gate_variants[method]
            x=gen.evaluate_gate(rep,idx,b,args.agents,chosen_gate,lambda m,j:simulate(rep,j,b,m,tables.get(m),args.agents,dispersion,np.random.default_rng(args.fault_seed+seed),args))
        elif method=='adaptive':x=adaptive(rep,idx,b,dispersion,q,args)
        else:x=simulate(rep,idx,b,method,tables.get(method),args.agents,-support if method=='support' else dispersion,np.random.default_rng(args.fault_seed+seed),args)
        e=x['error'];errors[method,b]=e;lo,hi,blocks=core.bootstrap_mean(e,groups,args.bootstrap,20261228)
        rec=dict(protocol=protocol,seed=seed,fault=fault,policy=method,budget=b,byte_cap=args.byte_cap,**core.metrics(e),mean_ci_low_m=lo,mean_ci_high_m=hi,blocks=blocks,mean_queries=x['queries'].mean(),mean_application_bytes=x['bytes'].mean(),zero_evidence_pct=100*np.mean(x['queries']==0),mean_rounds=x['rounds'].mean(),mean_proposals=x['proposals'].mean(),explicit_stop_pct=100*np.mean(x['stop']),byte_exit_pct=100*np.mean(x['byte_exit']),eval_s=time.perf_counter()-tic,gate_cooperative_pct=100*np.mean(x['gate_cooperative']) if 'gate_cooperative' in x else np.nan,gate_compact_pct=100*np.mean(x['gate_compact']) if 'gate_cooperative' in x else np.nan,gate_resilient_pct=100*np.mean(x['gate_resilient']) if 'gate_cooperative' in x else np.nan)
        rows.append(rec)
        if args.save_predictions and (not getattr(args,'prediction_compact',False) or (b==2 and (method in gate_variants or method in ('dispersion','individual_q','independent_q','coordinated_iql','round_robin_dispersion','cooperative_vdn','compact_frozen_vdn','compact_vdn','resilient_individual','resilient_vdn','validation_guard')))):preds.append(pd.DataFrame(dict(row_id=rowids,block=groups,fault=fault,policy=method,budget=b,acquired=x['queries'],application_bytes=x['bytes'],error_m=e,rounds=x['rounds'],proposals=x['proposals'])))
    for b in args.budgets:
        for a,c in [('individual_q','dispersion'),('individual_q','bandit'),('independent_q','individual_q'),('independent_q','round_robin_dispersion'),('independent_q','dispersion'),('coordinated_iql','independent_q'),('cooperative_vdn','coordinated_iql'),('cooperative_vdn','independent_q'),('cooperative_vdn','individual_q'),('cooperative_vdn','bandit'),('cooperative_vdn','dispersion'),('cooperative_vdn','round_robin_dispersion'),('compact_frozen_vdn','cooperative_vdn'),('compact_vdn','compact_frozen_vdn'),('resilient_vdn','compact_vdn'),('resilient_vdn','resilient_individual'),('resilient_vdn','individual_q'),('resilient_vdn','dispersion'),('resilient_individual','individual_q'),('validation_guard','dispersion'),('validation_guard','compact_vdn'),('validation_guard','resilient_vdn'),('validation_guard','individual_q'),('validation_guard','resilient_individual')]:
            if (a,b) not in errors or (c,b) not in errors:continue
            delta=errors[a,b]-errors[c,b];lo,hi,nb=core.bootstrap_mean(delta,groups,args.bootstrap,20261228);pairs.append(dict(protocol=protocol,seed=seed,fault=fault,budget=b,contrast=f'{a}-{c}',mean_delta_m=delta.mean(),ci95_low_m=lo,ci95_high_m=hi,blocks=nb))
    return rows,pairs,preds

def parse():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',default='data/lorawan_dataset_antwerp.csv');p.add_argument('--splits',default='reference_splits');p.add_argument('--output',default='results/v08');p.add_argument('--protocols',nargs='+',choices=[*gen.PROTOCOLS,'random'],default=['temporal','spatial']);p.add_argument('--seeds',nargs='+',type=int,default=[42,123,321,777,999]);p.add_argument('--epochs',type=int,default=30);p.add_argument('--rl-epochs',type=int,default=6);p.add_argument('--workers',type=int,default=20);p.add_argument('--bootstrap',type=int,default=1000);p.add_argument('--budgets',nargs='+',type=int,default=[1,2,3,6]);p.add_argument('--faults',nargs='+',choices=FAULTS,default=list(FAULTS));p.add_argument('--fault-seed',type=int,default=20261228);p.add_argument('--stop-m',type=float,default=1000);p.add_argument('--agents',type=int,default=4);p.add_argument('--lambda-m-per-byte',type=float,default=5);p.add_argument('--error-ref-m',type=float,default=1000);p.add_argument('--alpha',type=float,default=.15);p.add_argument('--gamma',type=float,default=1);p.add_argument('--eps-start',type=float,default=.9);p.add_argument('--eps-end',type=float,default=.1);p.add_argument('--batch',type=int,default=512);p.add_argument('--train-limit',type=int,default=0,help='zero means all training rows per RL epoch');p.add_argument('--byte-cap',type=int,default=0,help='0=no byte cap; otherwise >=22, includes discovery and reserved STOP');p.add_argument('--stage',choices=['v03','v04','both','v05','v06','all'],default='all');p.add_argument('--fixed-length',action='store_true',help='disable voluntary STOP/PASS for learning policies (matched acquired cardinality where feasible)');p.add_argument('--save-predictions',action='store_true');p.add_argument('--prediction-compact',action='store_true',help='with save-predictions retain prespecified methods only at cap 2');p.add_argument('--focus',action='store_true',help='evaluate main V0.7 methods only (including full-forward reference); training uses same prespecified controls');p.add_argument('--ablations',action='store_true',help='calibrate 11 one-factor gate variants; evaluate at K=2 only');return p.parse_args()

def main():
    args=parse();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Use empty output directory')
    assert 2<=args.agents<=8 and args.epochs>0 and args.rl_epochs>0 and args.batch>0 and args.train_limit>=0 and 0<args.alpha<=1 and 0<=args.gamma<=1 and 0<=args.eps_end<=args.eps_start<=1 and args.error_ref_m>0 and args.lambda_m_per_byte>=0 and args.bootstrap>=100 and args.workers>=1 and all(0<=b<=W for b in args.budgets) and any(b>0 for b in args.budgets) and (args.byte_cap==0 or args.byte_cap>=22)
    if args.ablations and (args.stage!='all' or 2 not in args.budgets):raise ValueError('--ablations requires --stage all and query cap 2')
    d=core.get_data(args.data,out,5,False);mask=d['mask'];sf=d['sf'];xy=d['xy'];y=d['y'];rows=[];pairs=[];history=[];meta=[];mlphist=[];validation=[]
    core.js(out/'manifest.json',dict(version='V0.8 gate ablations and statistical inference',status='running',args=vars(args),data_sha256=core.digest(args.data),python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,execution='CPU, <=4 BLAS threads; sequential seed loops'))
    with threadpool_limits(limits=min(args.workers,4)):
      for protocol in args.protocols:
        if protocol in ('east','west'):
          tr,va,te,groups,geo=gen.directional_split(d,protocol)
          s=np.full(len(mask),'purge',dtype='U12');s[tr]='train';s[va]='validation';s[te]='test'
          pd.DataFrame(dict(row_id=d['rowid'],split=s,spatial_tile=groups)).to_csv(out/f'split_{protocol}.csv.gz',index=False)
          core.js(out/f'split_{protocol}_audit.json',dict(**geo,train=len(tr),validation=len(va),test=len(te),purged=int((s=='purge').sum()),train_tiles=len(np.unique(groups[tr])),validation_tiles=len(np.unique(groups[va])),test_tiles=len(np.unique(groups[te]))))
        else:tr,va,te,groups=base.fixed_splits(d,Path(args.splits),protocol)
        tune,calib=base.split_val(va,groups,20261228);f=core.Features().fit(d,tr);z=np.nan_to_num(np.clip((d['raw']-f.lower)/f.scale,0,1));support,disp=base.gateway_scores(mask,xy,tr);group=groups_from_support(support,args.agents)
        pd.DataFrame(dict(gateway=core.COLS,group=group,train_support=support,dispersion_m2=disp)).to_csv(out/f'groups_{protocol}.csv',index=False)
        for seed in args.seeds:
          tic=time.perf_counter();predict,ep,logs=base.train_estimator(z,sf,mask,xy,tr,tune,seed,args.epochs);q,_=base.calibrate(predict,z,sf,mask,y,calib,support,disp);mlphist.extend(dict(protocol=protocol,seed=seed,**l) for l in logs)
          train_rep=Replay(z[tr],sf[tr],mask[tr],y[tr],predict,group);tables={}
          methods=['bandit','individual_q'] if args.stage=='v03' else ['independent_q'] if args.stage=='v04' else ['cooperative_vdn'] if args.stage=='v05' else ['bandit','individual_q','independent_q'] if args.stage=='both' else ['bandit','individual_q','independent_q','cooperative_vdn','compact_vdn','resilient_individual','resilient_vdn']
          augmented=None
          if any(m in ROBUST for m in methods):
            augmented=[Replay(z[tr],sf[tr],fault_mask(mask[tr],fault,args.fault_seed+seed+991,support,group),y[tr],predict,group) for fault in ('drop30','top_gateway')]
          for method in methods:
            tab,log=train(train_rep,method,disp,args,seed,args.agents,augmented);tab.save(out/f'q_{protocol}_{seed}_{method}.npz');tables[method]=tab;history.extend(dict(protocol=protocol,seed=seed,policy=method,**l) for l in log);print(protocol,seed,method,'trained',log[-1]['td_updates'],'TD updates',flush=True)
          del train_rep,augmented
          # Validation metrics reported before evaluating test; fixed RL hyperparameters, no test selection.
          vre=Replay(z[calib],sf[calib],mask[calib],y[calib],predict,group);vi=np.arange(len(calib))
          if 'independent_q' in tables:tables['coordinated_iql']=tables['independent_q']
          if 'cooperative_vdn' in tables:tables['compact_frozen_vdn']=tables['cooperative_vdn']
          for m in list(tables):
            for b in args.budgets:
                v=simulate(vre,vi,b,m,tables[m],args.agents,disp,np.random.default_rng(seed),args);validation.append(dict(protocol=protocol,seed=seed,policy=m,budget=b,mean_m=v['error'].mean(),mean_queries=v['queries'].mean(),mean_bytes=v['bytes'].mean()))
          del vre
          gate=None;gate_variants={}
          if all(m in tables for m in gen.EXPERTS if m!='dispersion'):
            gate_records=[]
            for known in gen.KNOWN:
              av=fault_mask(mask[calib],known,args.fault_seed+117,support,group)
              vre=Replay(z[calib],sf[calib],av,y[calib],predict,group);vi=np.arange(len(calib));ctx=gen.context(vre,vi,args.agents)
              for b in args.budgets:
                record=dict(row_id=d['rowid'][calib],block=groups[calib],budget=b,sf=ctx[:,0],available=ctx[:,1],groups=ctx[:,2],scenario=known)
                for m in gen.EXPERTS:
                  v=simulate(vre,vi,b,m,tables.get(m),args.agents,disp,np.random.default_rng(seed),args)
                  record[m+'_error']=v['error'];record[m+'_bytes']=v['bytes']
                gate_records.append(pd.DataFrame(record))
              del vre
            records=pd.concat(gate_records,ignore_index=True)
            gate=gen.fit_gate(records,args.lambda_m_per_byte)
            if args.ablations:
              gate_variants=gen.fit_gate_variants(records[records.budget.eq(2)],args.lambda_m_per_byte)
              pd.concat([t.assign(variant=m) for m,t in gate_variants.items()],ignore_index=True).to_csv(out/f'gate_ablations_{protocol}_{seed}.csv',index=False)
            del records,gate_records
            gate.to_csv(out/f'gate_{protocol}_{seed}.csv',index=False)
          for fault in args.faults:
            av=fault_mask(mask[te],fault,args.fault_seed,support,group)
            zz,clip=gen.stress_input(d['raw'][te],av,f,fault,args.fault_seed)
            if fault not in gen.STRESS:zz=z[te]
            rep=Replay(zz,sf[te],av,y[te],predict,group);a,b,c=evaluation(rep,args,seed,protocol,fault,groups[te],d['rowid'][te],support,disp,q,tables,out,gate,gate_variants)
            for rec in a:rec['rssi_clip_pct']=clip
            rows+=a;pairs+=b
            if c:pd.concat(c,ignore_index=True).to_csv(out/f'pred_{protocol}_{seed}_{fault}.csv.gz',index=False)
            del rep,c
          meta.append(dict(protocol=protocol,seed=seed,mlp_selected_epoch=ep,train_n=len(tr),tune_n=len(tune),calibration_n=len(calib),test_n=len(te),wall_s=time.perf_counter()-tic));
          for name,data in [('metrics',rows),('paired',pairs),('rl_training',history),('mlp_tuning',mlphist),('training',meta),('validation',validation)]:pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False)
          print(protocol,seed,'complete',flush=True)
    df=pd.DataFrame(rows);s=df.groupby(['protocol','fault','policy','budget','byte_cap']).agg(mean_m=('mean_m','mean'),median_m=('median_m','mean'),p95_m=('p95_m','mean'),seed_sd_mean=('mean_m','std'),queries=('mean_queries','mean'),application_bytes=('mean_application_bytes','mean'),zero_evidence_pct=('zero_evidence_pct','mean'),rounds=('mean_rounds','mean'),gate_cooperative_pct=('gate_cooperative_pct','mean'),rssi_clip_pct=('rssi_clip_pct','mean'),seeds=('seed','nunique')).reset_index();s.to_csv(out/'summary.csv',index=False)
    for (pr,fl),v in s.groupby(['protocol','fault']):
        fig,ax=plt.subplots(figsize=(8,5));
        for m,t in v.groupby('policy'):
            t=t.sort_values('application_bytes');ax.plot(t.application_bytes,t.mean_m,marker='o',label=m)
        ax.set(xlabel='Mean modeled application payload (bytes)',ylabel='Mean geodesic error (m)',title=f'{pr}: {fl}');ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(out/f'frontier_{pr}_{fl}.pdf');plt.close(fig)
    m=json.loads((out/'manifest.json').read_text());m['status']='completed';core.js(out/'manifest.json',m)
if __name__=='__main__':main()
