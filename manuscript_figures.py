#!/usr/bin/env python3
"""Regenerate final manuscript analysis figures from the archived evidence."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':9})
p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--output',default='results/manuscript_figures');a=p.parse_args()
root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
def save(fig,name):fig.savefig(out/name,bbox_inches='tight',pad_inches=.05);plt.close(fig)
blue='#276785';teal='#15806e';violet='#7855a2';orange='#bc6532';gray='#69717b';navy='#26445d'
def box(ax,x,y,w,h,t,fc='#f4f7f9',ec=navy,fs=8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.025,rounding_size=0.08',fc=fc,ec=ec,lw=1));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs)
def arrow(ax,x1,y1,x2,y2,c=blue,ls='-',lw=1.3,**kw):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=9,color=c,linestyle=ls,lw=lw,**kw))
# Two-plane architecture
fig,ax=plt.subplots(figsize=(7.1,4.7));ax.set(xlim=(0,12.5),ylim=(0,8.35));ax.axis('off')
ax.add_patch(Rectangle((.2,5.25),12.1,2.4,fc='#edf5f8',ec=blue,ls='--'));ax.text(.42,7.35,'EDGE PLANE — retained receiver observations',weight='bold',color=blue,fontsize=8.5)
for i,x in enumerate([.55,3.55,6.55,9.55]):
    box(ax,x,5.65,2.45,1.22,f'Gateway group {i+1}\nRetained RSSI\nLogical agent {i+1}','white',blue,7.7)
ax.add_patch(Rectangle((.2,.25),12.1,3.95,fc='#f2f7f3',ec=teal,ls='--'));ax.text(.42,3.93,'COORDINATOR PLANE — network-server-side service',weight='bold',color=teal,fontsize=8.5)
box(ax,.55,2.47,2.65,.90,'Discovery context\nIDs, SF, count','white',teal,7.5)
box(ax,3.58,2.47,2.67,.90,'Validation guard\nSelect expert','white',teal,7.5)
box(ax,6.63,2.47,2.7,.90,'Q-table mirrors\nFeasible arbiter','white',teal,7.5)
box(ax,9.71,2.47,2.14,.90,'Budget ledger\nSTOP / PASS','white',teal,7.5)
for x,x2 in [(3.2,3.58),(6.25,6.63),(9.33,9.71)]:arrow(ax,x,2.92,x2,2.92,teal)
for x in [1.775,4.775,7.775,10.775]:
    ax.plot([x,x],[5.65,5.08],color=gray,lw=1,ls='--')
ax.plot([1.775,10.775],[5.08,5.08],color=gray,ls='--',lw=1)
# Discovery enters on side of box, routing around title; internal arrows represent a single illustrative grant.
ax.plot([1.775,.08,.08],[5.08,5.08,2.92],color=gray,ls='--',lw=1);arrow(ax,.08,2.92,.55,2.92,gray,'--')
ax.text(3.42,4.78,'Discovery (8 + 2A B)',fontsize=8,color=gray,ha='center')
arrow(ax,8.75,3.37,8.75,5.65,orange,'--');ax.text(8.98,4.77,'Grant',fontsize=8,color=orange)
arrow(ax,7.05,5.65,7.05,3.37,blue);ax.text(6.82,4.47,'RSSI reply',fontsize=8,color=blue,ha='right')
ax.text(9.0,4.46,'10 B / acquisition',fontsize=7.6,color=navy)
box(ax,.75,.73,3.45,1.0,'Acquired RSSI, mask, SF\nFrozen MLP','white',teal,7.5)
box(ax,4.85,.73,2.75,1,'Location estimate\nCoordinates','white',teal,7.5)
box(ax,8.25,.73,3.55,1,'Offline only: GPS reference\nError, reward and joint TD','white',orange,7.5)
arrow(ax,7.98,2.47,7.98,2.08,blue);ax.plot([2.5,7.98],[2.08,2.08],color=blue,lw=1.2);arrow(ax,2.5,2.08,2.5,1.73,blue)
arrow(ax,4.2,1.23,4.85,1.23,teal);arrow(ax,7.6,1.23,8.25,1.23,orange,'--')
arrow(ax,10.05,1.73,9.0,2.47,orange,'--',connectionstyle='arc3,rad=-0.12')
ax.text(6.25,8.05,'Post-reception cooperative acquisition',ha='center',weight='bold',fontsize=10)
save(fig,'system_architecture.pdf')
# Timeline
fig,ax=plt.subplots(figsize=(7.1,3.8));ax.set(xlim=(0,12),ylim=(-.15,7.3));ax.axis('off')
lanes=[(1.05,'End device'),(4.05,'Gateway groups'),(7.25,'Coordinator'),(10.65,'Frozen MLP')]
for x,t in lanes:box(ax,x-1.0,6.55,2.0,.48,t,'#eef4f7',navy,8);ax.plot([x,x],[.18,6.55],ls=':',c=gray,lw=1)
def msg(x,y,x2,t,c=blue,ls='-'):arrow(ax,x,y,x2,y,c,ls);ax.text((x+x2)/2,y+.13,t,ha='center',va='bottom',fontsize=8,color=c)
msg(1.05,6.0,4.05,'Uplink')
msg(4.05,5.36,7.25,'Discovery IDs + SF',gray,'--')
box(ax,5.95,4.64,2.6,.46,'Guard + mirror lookup','#e8f4ef',teal,7.5)
msg(7.25,4.26,4.05,'Grant to group 2',orange,'--')
msg(4.05,3.64,7.25,'Acquired RSSI',blue)
box(ax,5.95,2.9,2.6,.46,'Update state; PASS','#e8f4ef',teal,7.5)
msg(7.25,2.51,4.05,'STOP (2 B reserved)',orange,'--')
msg(7.25,1.84,10.65,'RSSI, mask, SF',teal)
msg(10.65,1.13,7.25,'Position estimate',teal)
ax.text(6,.39,'Illustrative compact episode with early stopping; no remote Q-vector exchange.',ha='center',fontsize=8,color=gray)
save(fig,'acquisition_sequence.pdf')
# Tradeoffs: global and selective zoom; use original adaptive robustness summary
d=pd.read_csv(root/'reference_v07_complete/summary_all.csv')
d=d[(d.byte_cap==48)&(d.fault=='nominal')]
methods={'dispersion':('Dispersion',gray,'o'),'individual_q':('Individual Q',orange,'s'),'cooperative_vdn':('Explicit VDN',violet,'D'),'compact_vdn':('Compact VDN',teal,'^'),'validation_guard':('Guard',blue,'P')}
fig,axs=plt.subplots(2,2,figsize=(7.1,5.05),sharex=False)
for row,pr in enumerate(['temporal','spatial']):
    q=d[d.protocol.eq(pr)]
    for col in range(2):
        ax=axs[row,col]
        for m,(label,color,mark) in methods.items():
            t=q[q.policy.eq(m)].sort_values('budget')
            if col:
                if m=='cooperative_vdn':continue
                t=t[t.budget.eq(2)]
            ax.plot(t.mean_bytes,t.mean_m,marker=mark,color=color,label=label,lw=1.2,ms=5)
            if not col and m=='compact_vdn':
                for _,v in t.iterrows():
                    if v.budget in [1,2,3]: ax.annotate('K='+str(int(v.budget)),(v.mean_bytes,v.mean_m),xytext=(4,-9),textcoords='offset points',fontsize=7,color=color)
        if not col:
            t=q[q.policy.eq('full_forward')];ax.scatter(t.mean_bytes,t.mean_m,c='black',marker='*',s=75,label='Full forwarding',zorder=5)
        ax.set_title(f'{pr.capitalize()} — '+('all budgets' if col==0 else 'selective, K = 2'),fontsize=10)
        ax.grid(alpha=.22);ax.set_xlabel('Modeled bytes / uplink');ax.set_ylabel('Mean error (m)')
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.015),fontsize=8,frameon=False)
fig.tight_layout(rect=(0,.09,1,1));save(fig,'budget_tradeoffs.pdf')
# Forest plot nominal adaptive and fixed, mark Holm significant
d=pd.read_csv(root/'reference_v07_complete/paired_inference.csv');d=d[(d.fault=='nominal')&d.contrast.isin(['compact_vdn-individual_q','resilient_vdn-resilient_individual','validation_guard-dispersion'])]
fig,axs=plt.subplots(1,2,figsize=(7.1,3.85),sharey=True)
colors={'compact_vdn-individual_q':teal,'resilient_vdn-resilient_individual':violet,'validation_guard-dispersion':orange}
pos={'temporal':9,'spatial':6,'east':3,'west':0};offs={'compact_vdn-individual_q':.7,'resilient_vdn-resilient_individual':0,'validation_guard-dispersion':-.7}
for ax,fam,title in zip(axs,['adaptive','fixed_nominal'],['48-byte adaptive','Fixed cardinality']):
    for _,v in d[d.family.eq(fam)].iterrows():
        y=pos[v.protocol]+offs[v.contrast];c=colors[v.contrast];sig=v.p_holm<.05
        ax.errorbar(v.delta_m,y,xerr=[[v.delta_m-v.ci_low],[v.ci_high-v.delta_m]],fmt='*' if sig else 'o',ms=8 if sig else 4,color=c,capsize=2,lw=1.2)
    ax.axvline(0,color=gray,ls='--');ax.set_title(title);ax.set_xlabel('Paired mean error difference (m)');ax.set_yticks(list(pos.values()),[i.capitalize() for i in pos]);ax.grid(axis='y',alpha=.15)
labels=['Compact − individual','Resilient VDN − resilient individual','Guard − dispersion']
h=[Line2D([0],[0],c=c,marker='o',label=l) for c,l in zip(colors.values(),labels)]+[Line2D([0],[0],c='black',marker='*',linestyle='',label='Holm p < 0.05')]
fig.legend(handles=h,ncol=2,loc='lower center',bbox_to_anchor=(.5,-.015),frameon=False,fontsize=8)
fig.tight_layout(rect=(0,.14,1,1));save(fig,'paired_cooperative_effects.pdf')
# Exact byte threshold for fixed j and metadata d
fig,axs=plt.subplots(1,2,figsize=(7.1,2.7),sharey=True)
for ax,j in zip(axs,[1,2]):
    A=np.arange(j+1,31);D=np.linspace(1,64,200);aa,dd=np.meshgrid(A,D)
    delta=2+2*aa+6*j-dd*(aa-j)
    im=ax.pcolormesh(aa,dd,delta,cmap='RdBu_r',vmin=-40,vmax=40,shading='auto',rasterized=True)
    ax.plot(A,(2+2*A+6*j)/(A-j),c='black',ls='--',lw=1.4,label='Equal payload')
    ax.set(title=f'Acquire j = {j}',xlabel='Available receivers A',xlim=(j+.55,30),ylim=(1,64))
    if j<3: ax.scatter([3],[4],marker='o',s=42,facecolor='white',edgecolor='black',zorder=3)
    ax.legend(loc='upper right',fontsize=7,frameon=True)
axs[0].set_ylabel('Metadata d (bytes / receiver)')
fig.subplots_adjust(left=.1,bottom=.18,right=.87,wspace=.17,top=.88);cax=fig.add_axes([.89,.18,.025,.69]);fig.colorbar(im,cax=cax,label='Selective − full payload (B)',extend='both')
save(fig,'payload_break_even.pdf')
# Verified trained-policy trace conditional on initiated acquisition
d=pd.read_csv(root/'reference_diagnostics/conditional_stopping.csv')
g=d[d.first_rssi_bin.gt(0)].groupby(['protocol','policy','first_rssi_bin'],as_index=False)[['n','second_queries','voluntary_stop_after_first','byte_exit_after_first','cross_group_second']].sum()
fig,axs=plt.subplots(1,2,figsize=(7.1,2.7),sharey=True)
for ax,pr in zip(axs,['temporal','spatial']):
    for m in ['individual_q','cooperative_vdn','compact_vdn']:
        label,color,mark=methods[m];t=g[(g.protocol.eq(pr))&(g.policy.eq(m))]
        ax.plot(t.first_rssi_bin,100*t.second_queries/t.n,color=color,lw=1.8,marker=mark,label=label)
    ax.set(title=pr.capitalize(),xlabel='First acquired normalized RSSI bin',xticks=[1,2,3,4],xticklabels=['1 (weak)','2','3','4 (strong)'],ylim=(-4,104));ax.grid(alpha=.22)
axs[0].set_ylabel('Second acquisition (%)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.025),ncol=3,frameon=False,fontsize=8);fig.tight_layout(rect=(0,.12,1,1));save(fig,'learned_stopping.pdf')
d=pd.read_csv(root/'reference_v08_complete/contrast_summary.csv')
d=d[(d.family=='ablation_adaptive')&d.contrast.str.endswith('-validation_guard')].set_index('contrast')
variants=[('guard_m0','Margin 0'),('guard_m25','Margin 25'),('guard_m50','Margin 50'),('guard_n50','Support 50'),('guard_n250','Support 250'),('guard_b5','Blocks 5'),('guard_l0','Cost weight 0'),('guard_l10','Cost weight 10'),('guard_l20','Cost weight 20'),('guard_compact_only','Compact only'),('guard_resilient_only','Resilient only')]
y=np.arange(len(variants));v=np.array([d.loc[k+'-validation_guard','mean_delta_m'] for k,_ in variants])
w=np.array([d.loc[k+'-validation_guard','holm_error_wins'] for k,_ in variants]);obj=np.array([d.loc[k+'-validation_guard','mean_delta_objective'] for k,_ in variants])
fig,axs=plt.subplots(1,2,figsize=(7.1,3.8),sharey=True)
for ax,vals,label in [(axs[0],v,'Mean error difference (m)'),(axs[1],obj,'Mean objective difference (m-eq.)')]:
 ax.barh(y,vals,color=np.where(vals<0,teal,orange));ax.axvline(0,c=gray,lw=1);ax.set_xlabel(label);ax.set_yticks(y,[l for _,l in variants]);ax.grid(axis='x',alpha=.2)
axs[0].invert_yaxis();fig.tight_layout();save(fig,'guard_sensitivity.pdf')
