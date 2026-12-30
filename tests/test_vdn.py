import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import rl
class TestVDN(unittest.TestCase):
 def setUp(self):
  a=3; n=3;self.tab=rl.QTables(a);self.ids=np.array([[0,1,2,68,68,68],[0,1,68,68,68,68],[68]*6]);self.states=np.zeros((a,n),int);self.local=np.zeros((a,n,6),bool);self.local[0,0,0]=True;self.local[1,0,1]=True;self.local[2,0,2]=True;self.local[0,1,0]=True;self.local[0,1,1]=True;self.eligible=self.local.any(2)
 def test_exact_joint_scores(self):
  self.tab.q[0,0,rl.STOP]=1;self.tab.q[1,0,rl.STOP]=2;self.tab.q[2,0,rl.STOP]=3;self.tab.q[0,0,0]=5;self.tab.q[1,0,1]=9;self.tab.q[2,0,2]=4
  q=rl.joint_scores(self.tab,self.states,self.ids,self.local,self.eligible);np.testing.assert_equal(q[0,[0,1,2,6]],[10,13,7,6]);self.assertEqual(q[1,0],5);self.assertEqual(q[2,6],0);self.assertTrue(np.isneginf(q[0,3]));self.assertEqual(rl.joint_select(q[:2],np.random.default_rng(42),0,False)[0],1)
 def test_normalized_td_credit(self):
  # One row, three eligible agents, a query by agent 1, terminal reward 3.
  sl=slice(0,1);a=np.array([True]);pick=np.array([1]);r=np.array([3.]);before=self.tab.q.copy();td,updates=rl.joint_td_update(self.tab,self.states[:,sl],self.local[:,sl],self.eligible[:,sl],a,self.ids[sl],pick,r,self.states[:,sl],self.local[:,sl],self.eligible[:,sl],np.array([False]),.5,1,True)
  self.assertEqual(updates,1);self.assertAlmostEqual(td,3);self.assertAlmostEqual(float(self.tab.q[0,0,68]+self.tab.q[1,0,1]+self.tab.q[2,0,68]),1.5);self.assertEqual(self.tab.visits.sum(),3);self.assertEqual(self.tab.q[1,0,0],0)
 def test_bootstrap_exact_joint(self):
  self.tab.q[0,0,0]=2;self.tab.q[1,0,1]=3;self.tab.q[2,0,2]=4
  sl=slice(0,1);td,n=rl.joint_td_update(self.tab,self.states[:,sl],self.local[:,sl],self.eligible[:,sl],np.array([True]),self.ids[sl],np.array([0]),np.array([1.]),self.states[:,sl],self.local[:,sl],self.eligible[:,sl],np.array([True]),.5,1,False)
  self.assertAlmostEqual(td,3);self.assertEqual(n,1);self.assertAlmostEqual(float(self.tab.q[0,0,0]+self.tab.q[1,0,68]+self.tab.q[2,0,68]),3.5)
 def test_joint_fixed_mask(self):
  q=rl.joint_scores(self.tab,self.states[:,:2],self.ids[:2],self.local[:,:2],self.eligible[:,:2],False);self.assertTrue(np.isneginf(q[:,-1]).all());self.assertTrue((rl.joint_select(q,np.random.default_rng(42),1,True,False)<6).all())
 def test_policy_no_error_leak(self):
  # Evaluate scores solely from Q/state and discovered candidates: no error cache argument.
  q=rl.joint_scores(self.tab,self.states,self.ids,self.local,self.eligible);self.assertEqual(q.shape,(3,7))
 def test_simulation_budget_and_training(self):
  z=np.zeros((5,68),np.float32);mask=np.zeros((5,68),bool);mask[:4,:3]=True;z[:4,:3]=[.2,.6,.8];sf=np.full(5,7);y=np.column_stack([np.full(5,51.21),np.full(5,4.41)]);g=np.arange(68)%3
  def pred(z,sf,a):return np.column_stack([51.21+(.02-.004*a.sum(1)),np.full(len(z),4.41)])
  rep=rl.Replay(z,sf,mask,y,pred,g);args=SimpleNamespace(byte_cap=46,lambda_m_per_byte=5,error_ref_m=1000,gamma=1,alpha=.15,fixed_length=True)
  t=rl.QTables(3);idx=np.arange(5);x=rl.simulate(rep,idx,2,'cooperative_vdn',t,3,np.arange(68),np.random.default_rng(42),args,True,.9)
  self.assertTrue((x['bytes']<=46).all());self.assertTrue((x['queries']<=2).all());self.assertGreater(x['joint_updates'],0);self.assertGreater(t.visits.sum(),0);self.assertGreater(np.count_nonzero(t.q),0)
  self.assertEqual(x['queries'][-1],0)
if __name__=='__main__':unittest.main()
