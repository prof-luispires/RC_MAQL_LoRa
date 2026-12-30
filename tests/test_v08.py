import sys,unittest
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import generalization as g
from stats_v08 import holm,inference
class V08Tests(unittest.TestCase):
 def setUp(self):
  n=120
  self.d=pd.DataFrame(dict(row_id=np.arange(n),block=np.arange(n)%4,budget=2,sf=7,available=3,groups=3,dispersion_error=500,dispersion_bytes=36,compact_vdn_error=480,compact_vdn_bytes=34,resilient_vdn_error=475,resilient_vdn_bytes=36))
 def test_variants(self):
  v=g.fit_gate_variants(self.d,5)
  self.assertEqual(len(v),11)
  self.assertEqual(v['guard_m50'].chosen.iloc[0],'dispersion')
  self.assertEqual(v['guard_n250'].chosen.iloc[0],'dispersion')
  self.assertEqual(v['guard_b5'].chosen.iloc[0],'dispersion')
  self.assertEqual(v['guard_l0'].chosen.iloc[0],'resilient_vdn')
  self.assertEqual(v['guard_l20'].chosen.iloc[0],'compact_vdn')
  self.assertEqual(v['guard_resilient_only'].chosen.iloc[0],'resilient_vdn')
  self.assertEqual(v['guard_compact_only'].chosen.iloc[0],'compact_vdn')
 def test_duplicate_rows_not_support(self):
  d=pd.concat([self.d.iloc[:25]]*6)
  self.assertEqual(g.fit_gate(d,5).chosen.iloc[0],'dispersion')
 def test_exact_sign_and_holm(self):
  d,lo,hi,p=inference(np.ones(4),np.ones(4),np.random.default_rng(42),100,100)
  self.assertEqual((d,lo,hi,p),(1,1,1,.125))
  np.testing.assert_allclose(holm([.03,.01,.04]),[.06,.03,.06])
if __name__=='__main__':unittest.main()
