import sys,unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import rl
class TestRL(unittest.TestCase):
    def setUp(self):
        n=5;z=np.zeros((n,68),np.float32);mask=np.zeros((n,68),bool);mask[:4,0:3]=True;z[:4,0:3]=[.2,.6,.8];sf=np.full(n,7);y=np.column_stack([np.full(n,51.21),np.full(n,4.41)]);g=np.arange(68)%4
        def pred(z,sf,a):return np.column_stack([51.21+(.02-.004*a.sum(1)),np.full(len(z),4.41)])
        self.rep=rl.Replay(z,sf,mask,y,pred,g);self.args=SimpleNamespace(byte_cap=0,lambda_m_per_byte=5,error_ref_m=1000,gamma=1,alpha=.15);self.disp=np.arange(68,dtype=float);self.idx=np.arange(n)
    def test_group_assignment(self):
        g=rl.groups_from_support(np.array([100,90,80,10,2,1,0,0]),4);self.assertEqual(len(g),8);self.assertEqual(len(set(g)),4)
    def test_replay_hidden(self):
        np.testing.assert_equal(self.rep.strength[:,0],0);self.assertEqual(self.rep.strength[0,1],1);self.assertEqual(self.rep.strength[0,4],4);self.assertTrue(np.isnan(self.rep.err[4,1]));self.assertLess(self.rep.err[0,7],self.rep.err[0,0])
    def test_stop_and_empty(self):
        t=rl.QTables(1);x=rl.simulate(self.rep,self.idx,2,'individual_q',t,4,self.disp,np.random.default_rng(42),self.args);np.testing.assert_equal(x['queries'],0);self.assertEqual(x['bytes'][-1],10)
    def test_cap_and_cost(self):
        x=rl.simulate(self.rep,self.idx,2,'dispersion',None,4,self.disp,np.random.default_rng(42),self.args);np.testing.assert_equal(x['queries'],[2,2,2,2,0]);np.testing.assert_equal(x['bytes'],[36,36,36,36,10]);self.args.byte_cap=32;x=rl.simulate(self.rep,self.idx,2,'dispersion',None,4,self.disp,np.random.default_rng(42),self.args);np.testing.assert_equal(x['queries'],[1,1,1,1,0]);self.assertTrue((x['bytes']<=32).all())
    def test_independent_ledger(self):
        x=rl.simulate(self.rep,self.idx,2,'round_robin_dispersion',None,4,self.disp,np.random.default_rng(42),self.args);self.assertEqual(x['queries'][0],2);self.assertEqual(x['proposals'][0],5);self.assertEqual(x['bytes'][0],16+20+8+20)
    def test_td_updates(self):
        tab=rl.QTables(4);rl.simulate(self.rep,self.idx,2,'independent_q',tab,4,self.disp,np.random.default_rng(1),self.args,True,1);self.assertGreater(tab.visits.sum(),0);self.assertGreater(np.count_nonzero(tab.q),0);self.assertEqual(tab.visits[3].sum(),0)
    def test_fixed_length(self):
        self.args.fixed_length=True; t=rl.QTables(1);x=rl.simulate(self.rep,self.idx,2,"individual_q",t,4,self.disp,np.random.default_rng(42),self.args);np.testing.assert_equal(x["queries"],[2,2,2,2,0])
    def test_trace_does_not_change_controller(self):
        self.args.byte_cap=48
        t=rl.QTables(4);self.args.fixed_length=True
        a=rl.simulate(self.rep,self.idx,2,'compact_vdn',t,4,self.disp,np.random.default_rng(42),self.args)
        b=rl.simulate(self.rep,self.idx,2,'compact_vdn',t,4,self.disp,np.random.default_rng(42),self.args,trace=True)
        for key in ('queries','bytes','rounds','proposals','subset','error'):
            np.testing.assert_array_equal(a[key],b[key])
        self.assertEqual(int(b['first_bin'][0]),1)
        self.assertEqual(int(b['first_group'][0]),0)
        self.assertEqual(int(b['second_group'][0]),1)
        self.assertEqual(int(b['first_bin'][-1]),0)
    def test_batch_update(self):
        tab=rl.QTables(1);tab.update(0,np.array([1,1]),np.array([2,2]),np.array([1.,3.]),.5);self.assertAlmostEqual(tab.q[0,1,2],1);self.assertEqual(tab.visits[0,1,2],2)
if __name__=='__main__':unittest.main()
