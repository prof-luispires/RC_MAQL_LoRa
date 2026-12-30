import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import generalization as g
import rl
class GeneralizationTests(unittest.TestCase):
 def test_directional_guard_both(self):
  xy=np.column_stack([np.linspace(-3000,3000,1200),np.repeat(np.arange(12)*550,100)])
  for name in ('east','west'):
   tr,va,te,b,meta=g.directional_split({'xy':xy},name)
   self.assertEqual(len(set(tr)&set(te)),0)
   x=xy[:,0]*(1 if name=='east' else -1)
   self.assertGreaterEqual(x[te].min()-x[va].max(),100)
   self.assertGreaterEqual(x[va].min()-x[tr].max(),100)
 def test_shift_and_noise(self):
  raw=np.array([[-100.,np.nan,-80.],[-70.,np.nan,-90.]])
  mask=np.isfinite(raw);f=SimpleNamespace(lower=-120,scale=60)
  x,_=g.stress_input(raw,mask,f,'bias_minus6',42)
  np.testing.assert_allclose(x[mask],(raw[mask]-6+120)/60)
  self.assertTrue((x[~mask]==0).all())
  y,_=g.stress_input(raw,mask,f,'noise6',42);z,_=g.stress_input(raw,mask,f,'noise6',42)
  np.testing.assert_equal(y,z)
 def test_gate_requires_rows_and_blocks(self):
  n=120
  d=pd.DataFrame(dict(row_id=np.arange(n),block=np.arange(n)%4,budget=2,sf=7,available=3,groups=3,dispersion_error=500,dispersion_bytes=36,compact_vdn_error=470,compact_vdn_bytes=34,resilient_vdn_error=460,resilient_vdn_bytes=36))
  self.assertEqual(g.fit_gate(d,5).chosen.iloc[0],'compact_vdn') # tie, earlier expert
  self.assertEqual(g.fit_gate(d.iloc[:50],5).chosen.iloc[0],'dispersion')
  self.assertEqual(g.fit_gate(d.assign(block=0),5).chosen.iloc[0],'dispersion')
 def test_guard_inference_context_only(self):
  rep=SimpleNamespace(n=np.array([3,3]),sf=np.array([0,5]),valid=np.array([[1,1,1],[1,1,1]],bool),group=np.array([[0,1,2],[0,1,2]]))
  gate=pd.DataFrame([dict(budget=2,sf=7,available=3,groups=3,chosen='compact_vdn')])
  x=g.evaluate_gate(rep,np.array([0,1]),2,4,gate,lambda m,ix:dict(error=np.full(len(ix),10 if m=='compact_vdn' else 20),bytes=np.full(len(ix),36)))
  np.testing.assert_equal(x['error'],[10,20]);np.testing.assert_equal(x['gate_cooperative'],[True,False])
 def test_compound_mask(self):
  m=np.ones((100,68),bool);support=np.ones(68);groups=np.arange(68)%4
  a=rl.fault_mask(m,'compound',42,support,groups)
  self.assertTrue(np.all(a<=m));self.assertTrue(.45<a.mean()<.55)
if __name__=='__main__':unittest.main()
