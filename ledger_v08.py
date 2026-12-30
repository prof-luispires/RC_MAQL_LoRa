"""Counterfactual accounting sensitivity; no change to trajectories or physical costs."""
import argparse,pandas as pd
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--summary',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 d=pd.read_csv(a.summary);a2=d[(d.budget==2)&(d.byte_cap==48)];full=d[(d.budget==-1)&(d.byte_cap==48)]
 out=a2.merge(full,on=['campaign','protocol','fault','byte_cap'],suffixes=('_select','_full'),validate='many_to_one')
 out['delta_error_m']=out.mean_m_select-out.mean_m_full;out['delta_bytes']=out.mean_bytes_select-out.mean_bytes_full
 out['full_dominates']=(out.delta_error_m>=0)&(out.delta_bytes>=0)&((out.delta_error_m>0)|(out.delta_bytes>0))
 for lam in [1,5,10,20]:
  out[f'additional_full_bytes_break_even_lambda_{lam}']=out.delta_bytes+out.delta_error_m/lam
 out[['campaign','protocol','fault','policy_select','mean_m_select','mean_m_full','mean_bytes_select','mean_bytes_full','delta_error_m','delta_bytes','full_dominates']+[f'additional_full_bytes_break_even_lambda_{lam}' for lam in [1,5,10,20]]].to_csv(a.output,index=False)
if __name__=='__main__':main()
