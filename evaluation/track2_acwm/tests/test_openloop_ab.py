import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from acwm_eval.openloop_ab import pixel_metrics,jepa_similarity,robot_nade,rmfa,motion_smoothness,subject_consistency

class TestABScorers(unittest.TestCase):
    def test_pixel_identical_and_condition_excluded(self):
        g=np.zeros((4,16,16,3),np.uint8);g[1:]=50
        p=g.copy();p[0]=255
        r=pixel_metrics(g,p,eta=.01)
        self.assertEqual(r['psnr'],100);self.assertEqual(r['ssim'],1);self.assertEqual(r['mmse'],0)
        self.assertTrue(all(x['zero_mse'] for x in r['per_frame']))

    def test_gt_motion_weight_independent_of_prediction(self):
        g=np.zeros((4,16,16,3),np.uint8);g[1:,:4]=100
        a=pixel_metrics(g,g,eta=.01);b=pixel_metrics(g,np.zeros_like(g),eta=.01)
        self.assertEqual(a['mmse_denominator'],b['mmse_denominator']);self.assertGreater(b['mmse'],0)

    def test_jepa_is_unbiased_set_level_without_clipping(self):
        r=jepa_similarity(np.eye(2),np.eye(2))
        self.assertEqual(r['mmd_squared'],-1);self.assertGreater(r['jepa_similarity'],1)
        self.assertEqual(r['scope'],'set_level')

    def test_reader_failure_is_not_a_model_failure(self):
        g=np.zeros((3,2,2));p=g.copy();p[1,0]=np.nan;v=np.ones((3,2),bool);failure=np.zeros_like(v)
        r=robot_nade(g,p,v,failure,height=256,width=320)
        self.assertEqual(r['status'],'READOUT_PENDING');self.assertIsNone(r['nade'])
        failure[1,0]=True;r=robot_nade(g,p,v,failure,height=256,width=320)
        self.assertAlmostEqual(r['nade'],1/6)
        v[1,0]=False;failure[1,0]=False;r=robot_nade(g,p,v,failure,height=256,width=320)
        self.assertEqual(r['nade'],0)

    def test_rmfa_perfect_half_static_and_pending(self):
        g=np.zeros((12,4,5,2));g[...,0]=4;mask=np.ones((13,4,5),bool)
        self.assertEqual(rmfa(g,g,mask,tau=.2,floor=1)['score'],100)
        self.assertEqual(rmfa(g,g/2,mask,tau=.2,floor=1)['score'],50)
        self.assertEqual(rmfa(g,g*0,mask,tau=.2,floor=1)['score'],0)
        p=g.copy();p[0,0,0]=np.nan
        self.assertEqual(rmfa(g,p,mask,tau=.2,floor=1)['status'],'READOUT_PENDING')
        self.assertIsNone(rmfa(g*0,g*0,mask,tau=.2,floor=1)['score'])

    def test_rmfa_uses_gt_region_even_when_prediction_static(self):
        g=np.zeros((8,4,4,2));g[...,0]=.5;mask=np.ones((9,4,4),bool)
        r=rmfa(g,g*0,mask,tau=.1,floor=2)
        self.assertEqual(r['windows'][0]['active_count'],128)
        self.assertEqual(r['score'],75);self.assertEqual(r['windows'][0]['R_over_c'],.25)

    def test_static_smoothness_and_dynamic_gate(self):
        v=np.ones((5,16,16,3),np.uint8)*42
        self.assertEqual(motion_smoothness(v,v[2:-1])['score'],0)
        r=subject_consistency(np.ones((4,5)),dynamic_degree=0,gamma=.2)
        self.assertAlmostEqual(r['raw'],1);self.assertEqual(r['score'],0)

if __name__=='__main__':unittest.main()
