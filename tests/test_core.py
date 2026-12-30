import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import main
class TestCore(unittest.TestCase):
    def test_distance(self):
        y=np.array([[51.21,4.41],[0.,0.]])
        self.assertTrue(np.allclose(main.haversine(y,y),0))
        v=main.haversine(np.array([[0.,0.]]),np.array([[0.,1.]]))
        self.assertAlmostEqual(v[0],111194.9266,places=2)
    def test_projection(self):
        y=np.array([[51.21,4.41],[51.22,4.42]])
        np.testing.assert_allclose(main.PROJ.inverse(main.PROJ.forward(y)),y,atol=1e-12)
    def test_neighbor_weight(self):
        y=np.array([[1.,2.],[10.,20.]])
        ind=np.array([[0,1]])
        dist=np.array([[0.,2.]])
        np.testing.assert_allclose(main.neighbor_predict(ind,dist,y,2,True),[[1,2]])
        np.testing.assert_allclose(main.neighbor_predict(ind,dist,y,2,False),[[5.5,11.]])
    def test_features(self):
        d={"raw":np.array([[-100.,np.nan],[-80.,-90.],[-70.,np.nan]],dtype=np.float32),"mask":np.array([[True,False],[True,True],[True,False]]),"sf":np.array([7,9,12])}
        f=main.Features().fit(d,np.array([0,1]))
        x=f.transform(d)
        self.assertEqual(x.shape,(3,5))
        self.assertEqual(x[0,1],0)
        self.assertEqual(x[0,3],0)
        self.assertLess(f.upper,-70)
        self.assertTrue(np.isfinite(x).all())
    def test_metrics_bootstrap(self):
        e=np.array([1.,2.,3.,4.]);g=np.array(["a","a","b","b"])
        self.assertAlmostEqual(main.metrics(e)["mean_m"],2.5)
        lo,hi,n=main.bootstrap_mean(e,g,500,42)
        self.assertEqual(n,2);self.assertLessEqual(lo,2.5);self.assertGreaterEqual(hi,2.5)
if __name__=="__main__":unittest.main()
