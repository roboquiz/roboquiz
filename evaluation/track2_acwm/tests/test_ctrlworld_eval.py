import unittest,numpy as np
from acwm_eval.ctrlworld_eval_v1.common import starts
from acwm_eval.action_following_v2 import compare
class Contract(unittest.TestCase):
 def test_native_tail_covers_all_future_once(self):
  for n in [33,34,64,65,218,490,3497]:
   covered=0;rows=[]
   for s in starts(n):
    self.assertLessEqual(s+32,n-1);skip=max(0,covered-s);rows.extend(range(s+1+skip,s+33));covered=s+32
   self.assertEqual(rows,list(range(1,n)))
 def test_all_physical_future_frames_scored_no_reset_exclusions(self):
  n=65;y=np.tile([0,0,0,1,0,0,0,1,0]*2,(n,1)).astype(float);p=y.copy();p[32,0]=.1;p[33,9]=.2
  s,a=compare(y,p,np.arange(n)/25,np.arange(n)/25)
  self.assertEqual(s['N_arm_frames'],128);self.assertAlmostEqual(a['position_mm'].sum(),300.)
 def test_degenerate_rotation_does_not_remove_position_or_denominator(self):
  y=np.tile([0,0,0,1,0,0,0,1,0]*2,(4,1)).astype(float);p=y.copy();p[2,3:9]=0
  s,a=compare(y,p,np.arange(4)/25,np.arange(4)/25)
  self.assertEqual(s['N_arm_frames'],6);self.assertEqual(s['arms']['left']['position']['coverage'],1);self.assertIsNone(s['arms']['left']['rotation']['all_frame_metrics']['MAE_deg'])
 def test_invalid_command_islands_never_become_predicted_frames(self):
  from acwm_eval.ctrlworld_eval_v1.valid_windows import valid_forecasts
  v=np.r_[np.zeros(1,bool),np.ones(47,bool),np.zeros(5,bool),np.ones(31,bool),np.zeros(1,bool),np.ones(64,bool)]
  starts,available,runs=valid_forecasts(v)
  self.assertEqual(starts,[1,16,85,117]);self.assertEqual(int(available[1:].sum()),111)
  self.assertFalse(available[49:86].any())
  for start in starts:self.assertTrue(v[start:start+32].all())
 def test_missing_pose_preserves_full_denominator(self):
  y=np.tile([0,0,0,1,0,0,0,1,0]*2,(10,1)).astype(float);p=y.copy();p[3:6]=np.nan
  s,a=compare(y,p,np.arange(10)/25,np.arange(10)/25)
  self.assertEqual(s['N_arm_frames'],18);self.assertEqual(s['arms']['left']['position']['N_valid'],6)
  self.assertIsNone(s['arms']['left']['position']['all_frame_metrics']['MAE_mm'])
if __name__=='__main__':unittest.main()
