#!/usr/bin/env python3
"""RC-MAQL-LoRa v0.1 audit and v0.2 reproduction; CPU only, no RL yet."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import sklearn, scipy, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R=6371000.0
EXPECTED_HASH="d0acaa34ba7de0db4aceed9f511b2b73786065aeaafcebb0bc05b620c6e6947a"
COLS=[f"BS {j}" for j in range(1,69)]
SEED_SPLIT=20261227
def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()
def js(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if hasattr(x,"item") else str(x)),encoding="utf-8")
def haversine(y,p):
    y=np.deg2rad(y);p=np.deg2rad(p); d=p-y
    h=np.sin(d[:,0]/2)**2+np.cos(y[:,0])*np.cos(p[:,0])*np.sin(d[:,1]/2)**2
    return 2*R*np.arcsin(np.sqrt(np.clip(h,0,1)))
class Projection:
    """Fixed local equirectangular reference, not estimated from test data."""
    lat0,lon0=51.21,4.41
    def forward(self,y):
        return np.column_stack((R*np.cos(np.deg2rad(self.lat0))*np.deg2rad(y[:,1]-self.lon0),R*np.deg2rad(y[:,0]-self.lat0)))
    def inverse(self,p):
        return np.column_stack((self.lat0+np.rad2deg(p[:,1]/R),self.lon0+np.rad2deg(p[:,0]/(R*np.cos(np.deg2rad(self.lat0))))))
PROJ=Projection()
def get_data(data,out,hdop_max,allow_other):
    h=digest(data)
    if h!=EXPECTED_HASH and not allow_other: raise ValueError(f"Data digest differs from audited CSV: {h}. Use --allow-other-data deliberately.")
    d=pd.read_csv(data)
    d.columns=d.columns.str.strip().str.strip("'").str.strip('"')
    assert set(COLS+["RX Time","SF","HDOP","Latitude","Longitude"])<=set(d.columns)
    raw=d[COLS].to_numpy(dtype=np.float32)
    t=pd.to_datetime(d["RX Time"].astype(str).str.strip("'"),utc=True,format="mixed",errors="coerce")
    sf=pd.to_numeric(d.SF,errors="coerce").to_numpy()
    hdop=pd.to_numeric(d.HDOP,errors="coerce").to_numpy()
    y=d[["Latitude","Longitude"]].to_numpy(float)
    obs=raw!=-200
    invalid=obs&(~np.isfinite(raw)|(raw>0)|(raw < -150))
    mask=obs&~invalid
    valid_coord=np.isfinite(y).all(1)&(np.abs(y[:,0])<=90)&(np.abs(y[:,1])<=180)
    valid_time=t.notna().to_numpy()
    valid_sf=np.isin(sf,np.arange(7,13))
    valid_hdop=np.isfinite(hdop)&(hdop>0)&(hdop<=hdop_max)
    dup=d.duplicated(keep="first").to_numpy()
    keep=valid_coord&valid_time&valid_sf&valid_hdop&mask.any(1)&~dup
    rssi=np.where(mask,raw,np.nan)
    flags=pd.DataFrame({"row_id":np.arange(len(d)),"invalid_rssi_count":invalid.sum(1),"invalid_coordinate":~valid_coord,"invalid_time":~valid_time,"invalid_sf":~valid_sf,"invalid_hdop":~valid_hdop,"empty_fingerprint":~mask.any(1),"exact_duplicate":dup,"included":keep})
    flags.to_csv(out/"v01_row_quality.csv.gz",index=False)
    pd.DataFrame({"gateway":COLS,"n_raw_non_sentinel":obs.sum(0),"n_invalid":invalid.sum(0),"n_valid":mask.sum(0),"n_clean":mask[keep].sum(0),"mean_rssi":np.nanmean(rssi,axis=0),"median_rssi":np.nanmedian(rssi,axis=0),"min_rssi":np.nanmin(rssi,axis=0),"max_rssi":np.nanmax(rssi,axis=0)}).to_csv(out/"v01_gateway_audit.csv",index=False)
    pd.DataFrame({"reception_count":np.arange(0,69),"raw":np.bincount(obs.sum(1),minlength=69),"clean":np.bincount(mask[keep].sum(1),minlength=69)}).to_csv(out/"v01_reception_counts.csv",index=False)
    audit={
      "filename":Path(data).name,"sha256":h,"rows_raw":len(d),"columns":len(d.columns),"explicit_na":int(d.isna().sum().sum()),"raw_non_sentinel_mean":float(obs.sum(1).mean()),
      "sentinel_count":int((raw==-200).sum()),"sentinel_percent":float(100*(raw==-200).mean()),"positive_rssi_cells":int((raw>0).sum()),"invalid_rssi_cells":int(invalid.sum()),"rows_with_invalid_rssi":int(invalid.any(1).sum()),
      "positive_values":{str(k):int(v) for k,v in pd.Series(raw[raw>0]).value_counts().items()},"invalid_rssi_policy":"Mask cell; never infer sign; keep record if other valid receiver.",
      "hdop_threshold":hdop_max,"rows_above_hdop":int((hdop>hdop_max).sum()),"excluded_hard_quality":int((~keep).sum()),"rows_clean":int(keep.sum()),"rows_empty_after_cell_mask":int((~mask.any(1)).sum()),
      "exact_duplicate_rows":int(dup.sum()),"duplicate_timestamp_count":int(t.duplicated().sum()),"repeat_coordinates_count":int(d[["Latitude","Longitude"]].duplicated().sum()),
      "date_min":str(t.min()),"date_max":str(t.max()),"ordered_input":bool(t.is_monotonic_increasing),"sf_counts":{str(k):int(v) for k,v in pd.Series(sf).value_counts().sort_index().items()},
      "gateway_min_clean_support":int(mask[keep].sum(0).min()),"gateway_max_clean_support":int(mask[keep].sum(0).max()),"n_gateways_clean":int((mask[keep].sum(0)>0).sum()),"clean_receivers_mean":float(mask[keep].sum(1).mean()),
      "limitations":["No device identifier, SNR, gateway positions, failed uplinks, or per-gateway arrival times.","HDOP threshold and credible RSSI range are preliminary quality-control choices, not certified device limits.","Timestamp duplicates are retained absent evidence they are duplicates of the same transmission."]}
    js(out/"v01_audit.json",audit)
    rowid=np.flatnonzero(keep); date=t[keep].reset_index(drop=True); rssi=rssi[keep];mask=mask[keep];sf=sf[keep];y=y[keep];hdop=hdop[keep]
    day=date.dt.floor("D")
    daily=pd.DataFrame({"day":day,"n_valid_receivers":mask.sum(1),"SF":sf,"HDOP":hdop}).groupby("day").agg(n=("SF","size"),n_receivers_mean=("n_valid_receivers","mean"),hdop_median=("HDOP","median")).reset_index()
    daily.to_csv(out/"v01_daily.csv",index=False)
    print("V0.1 audit:",audit["rows_raw"],"raw ->",audit["rows_clean"],"clean; invalid cells",audit["invalid_rssi_cells"],flush=True)
    clean=dict(raw=rssi,mask=mask,sf=sf,y=y,xy=PROJ.forward(y),time=date,rowid=rowid,hdop=hdop,day=day)
    signatures=hash_rows(clean)
    loc=clean["xy"]
    sig=pd.DataFrame({"signature":signatures,"x":loc[:,0],"y":loc[:,1]}).groupby("signature").agg(n=("x","size"),xlo=("x","min"),xhi=("x","max"),ylo=("y","min"),yhi=("y","max"))
    repeats=sig[sig.n>1].copy()
    repeats["bbox_diagonal_m"]=np.hypot(repeats.xhi-repeats.xlo,repeats.yhi-repeats.ylo)
    summary={"unique_radio_signatures_rssi_sf":len(sig),"repeated_signature_groups":len(repeats),"records_with_repeated_signature":int(repeats.n.sum()),"repeated_groups_bbox_diagonal_gt_100m":int((repeats.bbox_diagonal_m>100).sum()),"max_repeated_group_bbox_diagonal_m":float(repeats.bbox_diagonal_m.max()) if len(repeats) else 0.0,"note":"Hash equality on cleaned RSSI and SF, not GPS/time. Bounding-box diagonal is a spread upper bound, not an actual trajectory distance."}
    js(out/"v01_fingerprint_ambiguity.json",summary)
    pd.DataFrame({"hdop_max":[2,3,5,10,20,100],"eligible_hdop_count":[int((np.isfinite(pd.to_numeric(d.HDOP,errors="coerce")) & (pd.to_numeric(d.HDOP,errors="coerce")>0) & (pd.to_numeric(d.HDOP,errors="coerce")<=t)).sum()) for t in [2,3,5,10,20,100]]}).to_csv(out/"v01_hdop_sensitivity.csv",index=False)
    return clean
def tiles(xy,size):
    q=np.floor(xy/size).astype(int)
    return np.array([f"{a}:{b}" for a,b in q])
def time_split(d,purge_hours):
    t=d["time"]; days=t.dt.floor("D")
    ct=days.value_counts().sort_index(); cum=ct.cumsum()/ct.sum()
    # Entire calendar days, cut immediately after the day nearest to cumulative targets.
    b1=ct.index[int(np.argmin(np.abs(cum.to_numpy()-.60)))]+pd.Timedelta(days=1)
    b2=ct.index[int(np.argmin(np.abs(cum.to_numpy()-.80)))]+pd.Timedelta(days=1)
    purge=pd.Timedelta(hours=purge_hours)
    tr=np.flatnonzero(t < b1-purge)
    va=np.flatnonzero((t>=b1)&(t<b2-purge))
    te=np.flatnonzero(t>=b2)
    return tr,va,te,{"cut1_utc":str(b1),"cut2_utc":str(b2),"purge_hours":purge_hours}
def spatial_split(d,tile_m,buffer_m,seed):
    xy=d["xy"]; group=tiles(xy,tile_m); allidx=np.arange(len(group))
    gs=GroupShuffleSplit(n_splits=1,test_size=.20,random_state=seed)
    tval, test=next(gs.split(allidx,groups=group))
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed+1).split(tval,groups=group[tval]))
    train, val=tval[a],tval[b]
    # Remove validation points within buffer of test and training points within buffer of retained validation or test.
    if buffer_m>0:
        val=val[cKDTree(xy[test]).query(xy[val],workers=1)[0]>=buffer_m]
        train=train[cKDTree(xy[np.r_[val,test]]).query(xy[train],workers=1)[0]>=buffer_m]
    assert not(set(group[train])&set(group[val]) or set(group[train])&set(group[test]) or set(group[val])&set(group[test]))
    return train,val,test,{"tile_m":tile_m,"buffer_m":buffer_m,"split_seed":seed}
def random_split(d,seed):
    idx=np.arange(len(d["y"])); a,te=train_test_split(idx,test_size=.20,random_state=seed)
    tr,va=train_test_split(a,test_size=.25,random_state=seed+1)
    return tr,va,te,{"split_seed":seed,"warning":"Diagnostic only; nearby and duplicate fingerprints can occur across splits."}
def hash_rows(d):
    # RSSI and SF only; missing value sentinel is encoded for equality, not as a physical measurement.
    a=np.column_stack([np.nan_to_num(d["raw"],nan=-200),d["sf"]]).astype(np.float32)
    return pd.util.hash_pandas_object(pd.DataFrame(a),index=False).to_numpy()
def check_split(d,splits,out,tile_m):
    fp=hash_rows(d); xy=d["xy"]; groups=tiles(xy,tile_m); results=[]
    for name,(tr,va,te,extra) in splits.items():
        assert len(tr)>0 and len(va)>0 and len(te)>0
        assert len(set(tr)&set(va))==len(set(tr)&set(te))==len(set(va)&set(te))==0
        s=np.full(len(xy),"purge",dtype="<U12")
        s[tr]="train";s[va]="validation";s[te]="test"
        pd.DataFrame({"row_id":d["rowid"],"split":s,"spatial_tile":groups,"time":d["time"]}).to_csv(out/f"split_{name}.csv.gz",index=False)
        mindist=cKDTree(xy[tr]).query(xy[te],workers=1)[0]
        unseen=~d["mask"][tr].any(0);test_unseen=d["mask"][te][:,unseen].any(1) if unseen.any() else np.zeros(len(te),bool)
        record={"protocol":name,"train":len(tr),"validation":len(va),"test":len(te),"purged":int((s=="purge").sum()),"train_tiles":len(set(groups[tr])),"val_tiles":len(set(groups[va])),"test_tiles":len(set(groups[te])),"train_test_shared_tiles":len(set(groups[tr])&set(groups[te])),"unseen_gateways_in_train":int(unseen.sum()),"test_rows_with_unseen_gateway_pct":float(100*test_unseen.mean()),"test_exact_fingerprint_seen_train_pct":float(100*np.isin(fp[te],fp[tr]).mean()),"test_exact_location_seen_train_pct":float(100*(mindist<1e-6).mean()),"nearest_train_distance_m_min":float(mindist.min()),"nearest_train_distance_m_median":float(np.median(mindist)),"train_time_max":str(d["time"].iloc[tr].max()),"test_time_min":str(d["time"].iloc[te].min()),**extra}
        results.append(record);print("split",name,len(tr),len(va),len(te),"purged",record["purged"],flush=True)
    pd.DataFrame(results).to_csv(out/"v01_split_audit.csv",index=False)
    return groups
class Features:
    def fit(self,d,tr):
        values=d["raw"][tr]; valid=values[np.isfinite(values)]
        self.lower=float(np.percentile(valid,1)); self.upper=float(np.percentile(valid,99));self.scale=max(self.upper-self.lower,1.0)
        return self
    def transform(self,d):
        v=np.where(d["mask"],np.clip((d["raw"]-self.lower)/self.scale,0,1),0)
        return np.column_stack([v,d["mask"].astype(np.float32),(d["sf"]-7)/5]).astype(np.float32)
def metrics(errors):
    e=np.asarray(errors);return {"n":len(e),"mean_m":float(e.mean()),"median_m":float(np.median(e)),"rmse_m":float(np.sqrt(np.mean(e**2))),"p90_m":float(np.quantile(e,.9)),"p95_m":float(np.quantile(e,.95)),"p99_m":float(np.quantile(e,.99)),"within_100m_pct":float(100*np.mean(e<=100)),"within_200m_pct":float(100*np.mean(e<=200)),"within_500m_pct":float(100*np.mean(e<=500))}
def bootstrap_mean(e,g,reps,seed):
    labels,inv=np.unique(g,return_inverse=True)
    counts=np.bincount(inv); sums=np.bincount(inv,weights=e)
    rng=np.random.default_rng(seed)
    sel=rng.integers(len(labels),size=(reps,len(labels)))
    means=sums[sel].sum(1)/counts[sel].sum(1)
    return float(np.quantile(means,.025)),float(np.quantile(means,.975)),len(labels)
def neighbor_predict(ind,dist,y,k,weighted):
    t=y[ind[:,:k]]
    if not weighted:return t.mean(1)
    d=dist[:,:k]
    zeros=d<1e-8
    has=zeros.any(1,keepdims=True)
    w=np.where(has,zeros.astype(float),1/np.maximum(d,1e-8))
    return (t*w[:,:,None]).sum(1)/w.sum(1,keepdims=True)

def evaluate(d,splits,groups,out,args):
    allmetrics=[]; tuning=[]; pred_dir=out/"predictions";pred_dir.mkdir(exist_ok=True)
    for name,(tr,va,te,extra) in splits.items():
      features=Features().fit(d,tr);x=features.transform(d)
      js(out/f"feature_scaler_{name}.json",{"RSSI_lower_training_p01":features.lower,"RSSI_upper_training_p99":features.upper,"feature_count":x.shape[1],"missing":"0 strength plus explicit 0 mask","SF":"(SF-7)/5","projection_origin":[PROJ.lat0,PROJ.lon0]})
      xy=d["xy"];y=d["y"]; qv=y[va];qt=y[te]
      # Fixed day/cell grouping for descriptive block bootstrap, not IID packet resampling.
      bg=d["day"].astype(str).to_numpy()[te] if name=="temporal" else groups[te]
      for seed in args.seeds:
        print("V0.2",name,"seed",seed,flush=True)
        predictions={}
        def add(model,pv,pt,train_sec,predict_sec,params):
            ev=haversine(qv,PROJ.inverse(pv)); pred=PROJ.inverse(pt); et=haversine(qt,pred)
            lo,hi,ng=bootstrap_mean(et,bg,args.bootstrap,args.split_seed)
            record={"protocol":name,"seed":seed,"model":model,"train_n":len(tr),"val_n":len(va),"test_n":len(te),"validation_mean_m":float(ev.mean()),"validation_median_m":float(np.median(ev)),"fit_s":train_sec,"test_predict_s":predict_sec,"test_predict_ms_per_record":1000*predict_sec/len(te),"mean_ci95_low_m":lo,"mean_ci95_high_m":hi,"bootstrap_blocks":ng,"params":json.dumps(params),**metrics(et)}
            allmetrics.append(record); predictions[model]=pred
            print(f"  {model:18s} mean={record['mean_m']:.2f} median={record['median_m']:.2f} p95={record['p95_m']:.2f}",flush=True)
        prior=np.median(xy[tr],axis=0); add("TrainMedian",np.repeat(prior[None,:],len(va),0),np.repeat(prior[None,:],len(te),0),0,0,{"reference":"coordinate-wise training median"})
        # Single kNN search shared by both uniform and inverse-distance candidates; only validation chooses k.
        tic=time.perf_counter(); nn=NearestNeighbors(n_neighbors=max(args.k_values),algorithm="brute",metric="euclidean",n_jobs=args.workers).fit(x[tr]); fit=time.perf_counter()-tic
        vd,vi=nn.kneighbors(x[va]);tic=time.perf_counter();td,ti=nn.kneighbors(x[te]); test_time=time.perf_counter()-tic
        for model,weighted in [("KNN",False),("WKNN",True)]:
            candidates=[]
            for k in args.k_values:
                pv=neighbor_predict(vi,vd,xy[tr],k,weighted)
                risk=float(haversine(qv,PROJ.inverse(pv)).mean());candidates.append((risk,k,pv))
                tuning.append({"protocol":name,"seed":seed,"model":model,"candidate":str(k),"validation_mean_m":risk})
            _,k,pv=min(candidates,key=lambda z:(z[0],z[1]))
            tic=time.perf_counter();pt=neighbor_predict(ti,td,xy[tr],k,weighted);aggregate_time=time.perf_counter()-tic
            add(model,pv,pt,fit,test_time+aggregate_time,{"k":k,"metric":"euclidean","weighted":weighted,"shared_search_k":max(args.k_values)})
        del nn,vd,vi,td,ti
        for cls,model in [(RandomForestRegressor,"RandomForest"),(ExtraTreesRegressor,"ExtraTrees")]:
            # Predeclared pilot tree parameters; no test tuning.
            params={"n_estimators":args.trees,"max_features":"sqrt","min_samples_leaf":2,"max_depth":24,"random_state":seed,"n_jobs":args.workers}
            m=cls(**params); tic=time.perf_counter();m.fit(x[tr],xy[tr]);fit=time.perf_counter()-tic
            pv=m.predict(x[va]);tic=time.perf_counter();pt=m.predict(x[te]);pred_time=time.perf_counter()-tic
            add(model,pv,pt,fit,pred_time,{k:v for k,v in params.items() if k!="n_jobs"})
            del m
        # MLP target normalization fitted on train. Epoch chosen by validation, never test.
        ym=xy[tr].mean(0);ys=np.maximum(xy[tr].std(0),1.0)
        m=MLPRegressor(hidden_layer_sizes=(128,64),activation="relu",solver="adam",alpha=1e-4,batch_size=512,learning_rate_init=0.001,random_state=seed,max_iter=1)
        import copy
        best=None;tic=time.perf_counter()
        for ep in range(1,args.epochs+1):
            m.partial_fit(x[tr],(xy[tr]-ym)/ys)
            if ep%5==0 or ep==1 or ep==args.epochs:
                pv=m.predict(x[va])*ys+ym
                loss=float(haversine(qv,PROJ.inverse(pv)).mean())
                tuning.append({"protocol":name,"seed":seed,"model":"MLP","candidate":str(ep),"validation_mean_m":loss})
                if best is None or loss<best[0]: best=(loss,ep,copy.deepcopy(m),pv)
        fit=time.perf_counter()-tic; _,ep,m,pv=best
        tic=time.perf_counter();pt=m.predict(x[te])*ys+ym; pred_time=time.perf_counter()-tic
        add("MLP",pv,pt,fit,pred_time,{"hidden":[128,64],"epochs_selected":ep,"max_epochs":args.epochs,"validation_checkpoint":True,"batch":512})
        # Store paired per-row predictions and errors for reproducibility and downstream tests.
        table=pd.DataFrame({"row_id":d["rowid"][te],"time":d["time"].iloc[te].astype(str).to_numpy(),"latitude":qt[:,0],"longitude":qt[:,1],"SF":d["sf"][te],"HDOP":d["hdop"][te],"receiver_count":d["mask"][te].sum(1),"spatial_tile":groups[te],"bootstrap_block":bg})
        for mod,p in predictions.items():
            table[f"{mod}_lat"]=p[:,0];table[f"{mod}_lon"]=p[:,1];table[f"{mod}_error_m"]=haversine(qt,p)
        table.to_csv(pred_dir/f"{name}_seed{seed}.csv.gz",index=False)
        pd.DataFrame(allmetrics).to_csv(out/"v02_metrics.csv",index=False)
        pd.DataFrame(tuning).to_csv(out/"v02_validation_tuning.csv",index=False)
    return pd.DataFrame(allmetrics)

def plots_and_summaries(d,splits,out,metricsdf):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150})
    p=out/"figures";p.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(p/(name+".png"),dpi=180);fig.savefig(p/(name+".pdf"));plt.close(fig)
    # Spatial split, mark purged points beneath other partitions.
    if "spatial" in splits:
        fig,ax=plt.subplots(figsize=(7,5))
        tr,va,te,_=splits["spatial"]; xy=d["xy"];keep=np.ones(len(xy),bool);keep[np.r_[tr,va,te]]=False
        for idx,label,col in [(np.flatnonzero(keep),"Buffer exclusion","#b8b8b8"),(tr,"Train","#34699a"),(va,"Validation","#d09625"),(te,"Test","#a34062")]:
            ax.scatter(xy[idx,0]/1000,xy[idx,1]/1000,s=2,alpha=.45,c=col,label=f"{label} ({len(idx):,})",rasterized=True)
        ax.set(xlabel="East offset (km)",ylabel="North offset (km)",title="Spatial hold-out and buffer separation",aspect="equal");ax.legend(loc="best",markerscale=3,fontsize=8)
        save(fig,"spatial_split")
    fig,ax=plt.subplots(figsize=(8,4)); daily=pd.read_csv(out/"v01_daily.csv")
    ax.plot(pd.to_datetime(daily.day),daily.n,c="#34699a");ax.set(title="Clean observations over time",ylabel="Messages per observed day",xlabel="UTC time");fig.autofmt_xdate();save(fig,"daily_counts")
    fig,ax=plt.subplots(figsize=(7,4)); rec=pd.read_csv(out/"v01_reception_counts.csv");rec=rec[rec.reception_count<=6];ax.bar(rec.reception_count,rec.clean,color="#34699a");ax.set(xlabel="Valid receiving gateways",ylabel="Messages",title="Reception multiplicity after quality control");save(fig,"receive_count")
    fig,ax=plt.subplots(figsize=(8,4.5)); g=pd.read_csv(out/"v01_gateway_audit.csv");ax.bar(np.arange(1,69),g.n_clean,color="#34699a");ax.set(xlabel="Gateway ID",ylabel="Valid observations (log scale)",yscale="symlog",title="Unequal gateway support");save(fig,"gateway_support")
    if metricsdf is None or metricsdf.empty:return
    g=metricsdf.groupby(["protocol","model"],as_index=False).agg(mean_m=("mean_m","mean"),median_m=("median_m","mean"),p95_m=("p95_m","mean"),seed_std_mean_m=("mean_m","std"),num_seeds=("seed","nunique"))
    g.to_csv(out/"v02_summary.csv",index=False)
    order=["TrainMedian","KNN","WKNN","RandomForest","ExtraTrees","MLP"];protocols=list(splits)
    fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(len(order));w=.24
    for i,prot in enumerate(protocols):
        v=g[g.protocol==prot].set_index("model").reindex(order)
        ax.bar(x+(i-(len(protocols)-1)/2)*w,v.mean_m,w,label=prot)
    ax.set_xticks(x,order,rotation=20);ax.set(ylabel="Mean geodesic error (m)",title="Full-fingerprint baseline comparison");ax.legend();save(fig,"mean_error")
    for prot in protocols:
      f=sorted((out/"predictions").glob(f"{prot}_seed*.csv.gz"))[0];q=pd.read_csv(f)
      fig,ax=plt.subplots(figsize=(7,4.5))
      for mod in order:
        e=np.sort(q[f"{mod}_error_m"]);ax.plot(e,np.arange(1,len(e)+1)/len(e),label=mod,linewidth=1.6)
      ax.set(xlabel="Geodesic localization error (m)",ylabel="Empirical CDF",title=f"Error distribution: {prot}");ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,"cdf_"+prot)
    detail=[]
    for f in (out/"predictions").glob("*.csv.gz"):
      q=pd.read_csv(f); prot,seedpart=f.name.split("_seed")
      for col in ["SF","receiver_count"]:
       for val,subset in q.groupby(col):
        for mod in order:detail.append({"protocol":prot,"seed":int(seedpart.split(".")[0]),"stratifier":col,"stratum":val,"model":mod,**metrics(subset[f"{mod}_error_m"].to_numpy())})
    pd.DataFrame(detail).to_csv(out/"v02_stratified.csv",index=False)

def parse():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--data",type=Path,required=True);a.add_argument("--output",type=Path,required=True);a.add_argument("--workers",type=int,default=8)
    a.add_argument("--seeds",type=int,nargs="+",default=[42]);a.add_argument("--split-seed",type=int,default=SEED_SPLIT);a.add_argument("--protocols",nargs="+",choices=["temporal","spatial","random"],default=["temporal","spatial","random"])
    a.add_argument("--tile-m",type=float,default=500);a.add_argument("--buffer-m",type=float,default=100);a.add_argument("--purge-hours",type=float,default=24);a.add_argument("--hdop-max",type=float,default=5)
    a.add_argument("--trees",type=int,default=100);a.add_argument("--epochs",type=int,default=40);a.add_argument("--k-values",type=int,nargs="+",default=[3,7,15,31]);a.add_argument("--bootstrap",type=int,default=500)
    a.add_argument("--audit-only",action="store_true");a.add_argument("--allow-other-data",action="store_true")
    return a.parse_args()
def main():
    args=parse()
    if args.output.exists() and any(args.output.iterdir()):raise SystemExit("Output directory is non-empty: select a new --output.")
    args.output.mkdir(parents=True,exist_ok=True)
    assert args.workers>0 and args.trees>0 and args.epochs>0 and args.bootstrap>0 and min(args.k_values)>0
    js(args.output/"run_manifest.json",{"version":"V0.2","config":vars(args),"python":sys.version,"platform":platform.platform(),"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,"run_status":"started"})
    d=get_data(args.data,args.output,args.hdop_max,args.allow_other_data)
    splitfn={"temporal":lambda:time_split(d,args.purge_hours),"spatial":lambda:spatial_split(d,args.tile_m,args.buffer_m,args.split_seed),"random":lambda:random_split(d,args.split_seed)}
    splits={p:splitfn[p]() for p in args.protocols}
    groups=check_split(d,splits,args.output,args.tile_m)
    with threadpool_limits(limits=min(4,args.workers),user_api="blas"):
      results=None if args.audit_only else evaluate(d,splits,groups,args.output,args)
    # plots function's spatial panel is conditional
    plots_and_summaries(d,splits,args.output,results)
    manifest=json.loads((args.output/"run_manifest.json").read_text());manifest["run_status"]="completed";manifest["data_sha256"]=digest(args.data);js(args.output/"run_manifest.json",manifest)
if __name__=="__main__":main()
