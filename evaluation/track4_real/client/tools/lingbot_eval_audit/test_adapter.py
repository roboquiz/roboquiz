import unittest
import numpy as np
from tools.lingbot_eval_audit.adapter import (
    joint14_to_native30,joint14_to_canonical16,va_initial_actions,
    normalize16,vla_to_absolute14,PIPER_TO_NATIVE30,PIPER_TO_CANONICAL16)

class ContractTests(unittest.TestCase):
    def test_padding_units_and_indices(self):
        q=np.array([.1,.2,.3,.4,.5,.6,.007,.8,.9,1.,1.1,1.2,1.3,.014],np.float32)
        n=joint14_to_native30(q)
        np.testing.assert_array_equal(n[PIPER_TO_NATIVE30],q)
        np.testing.assert_array_equal(n[:14],np.zeros(14))
        self.assertEqual(n[20],0);self.assertEqual(n[27],0)
        c=joint14_to_canonical16(q)
        self.assertEqual(c[6],0);self.assertEqual(c[14],0)
        np.testing.assert_array_equal(c[PIPER_TO_CANONICAL16],q)

    def test_drop_only_conditioning_prefix(self):
        raw=np.zeros((30,2,12),np.float32)
        raw[:,0,:]=999
        for ch in range(30):
            raw[ch,1,:]=ch+np.arange(12)*.01
        all_rows,future=va_initial_actions(raw)
        self.assertEqual(all_rows.shape,(24,30));self.assertEqual(future.shape,(12,14))
        np.testing.assert_allclose(future[0],PIPER_TO_NATIVE30)
        self.assertLess(float(future.max()),30)

    def test_real_delta_inverse_before_joint_add(self):
        current=np.arange(14,dtype=np.float32)*.01
        current[[6,13]]=[.02,.03]
        stats={'q01':np.arange(16,dtype=np.float32)*-.2-1,
               'q99':np.arange(16,dtype=np.float32)*.3+2}
        delta=np.arange(16,dtype=np.float32)*.001
        delta[[7,15]]=[.011,.071]
        norm=normalize16(delta,stats)
        padded=np.pad(norm,(0,59))[None,:]
        decoded,absolute=vla_to_absolute14(padded,current,stats)
        np.testing.assert_allclose(decoded[0],delta,atol=1e-6)
        expected=delta[PIPER_TO_CANONICAL16]+current
        expected[[6,13]]=delta[[7,15]]
        np.testing.assert_allclose(absolute[0],expected,atol=1e-6)

if __name__=='__main__':unittest.main()
