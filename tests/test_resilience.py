import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import rl
class ResilienceTests(unittest.TestCase):
 def setUp(self):
  self.z=np.zeros((12,68),np.float32);self.mask=np.zeros((12,68),bool);self.mask[:10,:3]=True
  self.sf=np.full(12,7);self.y=np.column_stack([np.full(12,51.21),np.full(12,4.41)]);self.g=np.arange(68)%3
  self.pred=lambda z,sf,a:np.column_stack([51.21+(.02-.004*a.sum(1)),np.full(len(z),4.41)])
  self.rep=rl.Replay(self.z,self.sf,self.mask,self.y,self.pred,self.g)
  self.args=SimpleNamespace(byte_cap=48,lambda_m_per_byte=5,error_ref_m=1000,gamma=1,alpha=.15,fixed_length=True,rl_epochs=2,train_limit=0,budgets=[1,2],batch=3,eps_start=.9,eps_end=.1)
 def test_compact_ledger(self):
  for m in ['compact_vdn','resilient_vdn','compact_frozen_vdn']:
   r=rl.simulate(self.rep,np.arange(12),2,m,rl.QTables(3),3,np.arange(68),np.random.default_rng(42),self.args)
   np.testing.assert_equal(r['queries'][:10],np.full(10,2))
   np.testing.assert_equal(r['bytes'],10+2*self.rep.n+10*r['queries'])
   self.assertEqual(r['proposals'].sum(),0); self.assertTrue(np.all(r['bytes']<=48))
 def test_v05_control_retained(self):
  r=rl.simulate(self.rep,np.arange(12),2,'cooperative_vdn',rl.QTables(3),3,np.arange(68),np.random.default_rng(42),self.args)
  np.testing.assert_equal(r['queries'][:10],np.ones(10));self.assertTrue(np.all(r['bytes']<=48))
 def test_group_outage(self):
  support=np.zeros(68);support[0]=100
  out=rl.fault_mask(self.mask,'group_outage',42,support,self.g)
  self.assertFalse(out[:,self.g==0].any()); np.testing.assert_equal(out[:,self.g!=0],self.mask[:,self.g!=0]);self.assertTrue(np.all(out<=self.mask))
 def test_drop50_reproducibility(self):
  m=rl.fault_mask(self.mask,'drop50',42,np.zeros(68),self.g);np.testing.assert_equal(m,rl.fault_mask(self.mask,'drop50',42,np.zeros(68),self.g));self.assertTrue(np.all(m<=self.mask))
 def test_robust_schedule_and_episodes(self):
  aug=[rl.Replay(self.z,self.sf,rl.fault_mask(self.mask,f,42,np.ones(68),self.g),self.y,self.pred,self.g) for f in ('drop30','top_gateway')]
  _,a=rl.train(self.rep,'resilient_vdn',np.arange(68),self.args,42,3,aug)
  _,b=rl.train(self.rep,'resilient_individual',np.arange(68),self.args,42,3,aug)
  for x,y in zip(a,b):
   self.assertEqual(x['episodes'],12)
   for field in ('nominal_episodes','drop30_episodes','top_gateway_episodes'):self.assertEqual(x[field],y[field])
   self.assertEqual(sum(x[f] for f in ('nominal_episodes','drop30_episodes','top_gateway_episodes')),12)
if __name__=='__main__':unittest.main()
