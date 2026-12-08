import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from acwm_eval.anypos_v2.data import encode,ROT,XYZ
from acwm_eval.anypos_v2.runtime import errors
class Contracts(unittest.TestCase):
 def test_rotation_sign_and_order(self):
  q=Rotation.from_euler("xyz",[[12,33,74]],degrees=True).as_quat()
  pose=np.c_[np.array([[.1,.2,.3]]),q[:,[3,0,1,2]]];a=encode(pose);pose[:,3:]*=-1
  np.testing.assert_allclose(a,encode(pose))
  r=Rotation.from_quat(q).as_matrix();np.testing.assert_allclose(a[:,3:6],r[:,:,0],atol=1e-6)
 def test_known_metric_units(self):
  p=np.array([[0,0,0,1,0,0,0,1,0]*2],np.float32);g=p.copy();p[0,0]=.02
  x,a,b=errors(p,g);self.assertAlmostEqual(float(x[0,0]),.02,places=6);self.assertEqual(float(a[0,0]),0)
  p[0,3:9]=[0,1,0,-1,0,0];_,a,_=errors(p,g);self.assertAlmostEqual(float(a[0,0]),90,places=4)
 def test_degenerate_not_free_success(self):
  g=np.array([[0,0,0,1,0,0,0,1,0]*2],np.float32);p=np.zeros_like(g)
  x,a,b=errors(p,g);self.assertTrue(b.all());self.assertTrue(np.isinf(x).all());self.assertTrue(np.isinf(a).all())
 def test_raw_rotation_dimensions(self):
  self.assertEqual(set(ROT)&set(XYZ),set());self.assertEqual(len(ROT),12);self.assertEqual(sorted(ROT+XYZ),list(range(18)))
if __name__=="__main__":unittest.main()
