import unittest
import numpy as np
from tools.lingbot_eval_audit.adapter import normalize16
from tools.lingbot_eval_server.adapter import decode_actions,validate_stats


class LingbotAdapterTests(unittest.TestCase):
    def setUp(self):
        self.stats={'q01':[-1.]*16,'q99':[1.]*16}
        self.state=np.array([0.,.5,-.5,0.,0.,0.,.04]*2,dtype=np.float32)

    def test_gripper_is_absolute_and_raw_negative_value_is_preserved(self):
        native=np.zeros((50,16),dtype=np.float32);native[:,0]=.01;native[:,7]=-.01;native[:,15]=.02
        norm=np.pad(normalize16(native,self.stats),((0,0),(0,59)))
        actions,details=decode_actions(norm,self.state,self.stats)
        np.testing.assert_allclose(actions[:,0],.01,atol=1e-6)
        np.testing.assert_allclose(actions[:,6],0,atol=1e-6)
        np.testing.assert_allclose(actions[:,13],.02,atol=1e-6)
        np.testing.assert_allclose(np.array(details['rawJoint14Actions'])[:,6],-.01,atol=1e-6)
        self.assertEqual(details['clipping']['valueCount'],50)

    def test_new_observation_is_added_once_not_accumulated(self):
        native=np.zeros((50,16),dtype=np.float32);native[:,0]=.01;native[:,7]=.02;native[:,15]=.02
        norm=np.pad(normalize16(native,self.stats),((0,0),(0,59)))
        first,_=decode_actions(norm,self.state,self.stats)
        second_state=self.state.copy();second_state[0]=.2
        second,_=decode_actions(norm,second_state,self.stats)
        np.testing.assert_allclose(second[:,0]-first[:,0],.2,atol=1e-6)
        self.assertAlmostEqual(float(second[-1,0]),.21,places=5)

    def test_bad_width_nonfinite_or_statistics_rejected(self):
        with self.assertRaises(ValueError):decode_actions(np.zeros((50,14)),self.state,self.stats)
        data=np.zeros((50,75));data[-1,-1]=np.nan
        with self.assertRaises(ValueError):decode_actions(data,self.state,self.stats)
        with self.assertRaises(ValueError):validate_stats({'observation.state':{'q01':[0]*16,'q99':[-1]*16},'action':self.stats})


if __name__=='__main__':unittest.main()
