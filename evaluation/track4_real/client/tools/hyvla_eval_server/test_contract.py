"""Offline pose-contract regressions; never loads model weights or contacts ROS."""
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.hyvla_eval_server.adapter import (
    native_to_umi, umi_to_native, pose_to_row6d20, posquat16_to_wire,
    wire_to_posquat16, relative_to_absolute,
)


def transforms(pose,offset):
    out=np.repeat(np.eye(4)[None],len(pose),axis=0)
    out[:,:3,:3]=Rotation.from_quat(pose[:,offset+3:offset+7]).as_matrix()
    out[:,:3,3]=pose[:,offset:offset+3]
    return out


def reference_relative(umi):
    """Independent homogeneous-matrix implementation of the training target."""
    out=np.empty((len(umi),20))
    for i,j in ((0,0),(8,10)):
        t=transforms(umi,i);relative=np.linalg.inv(t[0])@t
        out[:,j:j+3]=relative[:,:3,3]
        out[:,j+3:j+9]=relative[:,:2,:3].reshape(-1,6)
        out[:,j+9]=umi[:,i+7]
    return out


class ContractTests(unittest.TestCase):
    def setUp(self):
        fixture=Path(__file__).parents[1]/'agilex_eval_client/tests/fixtures/t2_id2_episode49_frames0_30.json'
        rows=json.loads(fixture.read_text())['rows']
        self.native=np.asarray([r['leftPoseXyzXyzw']+[r['joint14'][6]]+
                               r['rightPoseXyzXyzw']+[r['joint14'][13]] for r in rows])

    def assertSamePose(self,a,b):
        for i in (0,8):
            np.testing.assert_allclose(transforms(a,i),transforms(b,i),atol=1e-12)
            np.testing.assert_allclose(a[:,i+7],b[:,i+7],atol=1e-12)

    def test_recorded_fixture_roundtrip_and_source_geometry(self):
        umi=native_to_umi(self.native)
        np.testing.assert_allclose(umi[:,0],self.native[:,1])
        np.testing.assert_allclose(umi[:,1],-self.native[:,0])
        np.testing.assert_allclose(umi[:,2],self.native[:,2])
        self.assertSamePose(umi_to_native(umi),self.native)
        self.assertSamePose(relative_to_absolute(reference_relative(umi),umi[0]),self.native)

    def test_relative_actions_are_against_chunk_origin_not_accumulated(self):
        umi=native_to_umi(self.native)
        relative=reference_relative(umi)
        # A constant 2 cm offset repeated across the chunk must stay 2 cm,
        # not accumulate into 62 cm. It is expressed in the rotated wrist.
        relative[:,0:3]=[.02,.01,-.03]
        decoded=relative_to_absolute(relative,umi[0])
        np.testing.assert_allclose(decoded[:,0:3],np.broadcast_to(decoded[0,:3],(len(decoded),3)),atol=1e-12)
        expected_umi=umi[0,:3]+Rotation.from_quat(umi[0,3:7]).apply([.02,.01,-.03])
        np.testing.assert_allclose(native_to_umi(decoded)[0,:3],expected_umi,atol=1e-12)

    def test_row_column_rotation_contract_and_physical_gripper_width(self):
        pose=self.native[0].copy();pose[3:7]=Rotation.from_euler('xyz',[.4,-.3,.8]).as_quat()
        pose[7]=.04;pose[15]=.08
        wire=posquat16_to_wire(pose)
        np.testing.assert_allclose(wire[[9,19]],[.5,1.])
        self.assertSamePose(wire_to_posquat16(wire)[None],pose[None])
        umi=native_to_umi(pose);state=pose_to_row6d20(umi)
        matrix=Rotation.from_quat(umi[3:7]).as_matrix()
        np.testing.assert_allclose(state[3:9],matrix[:2,:].reshape(-1))
        np.testing.assert_allclose(state[[9,19]],[.04,.08])
        self.assertFalse(np.allclose(state[3:9],matrix[:,:2].T.reshape(-1)))

    def test_identity_slot_and_absolute_gripper_are_preserved(self):
        umi=native_to_umi(self.native);relative=reference_relative(umi)
        np.testing.assert_allclose(relative[0,:9],[0,0,0,1,0,0,0,1,0],atol=1e-12)
        relative[:,9]=.06;relative[:,19]=.01
        decoded=relative_to_absolute(relative,umi[0])
        np.testing.assert_allclose(decoded[:,7],.06)
        np.testing.assert_allclose(decoded[:,15],.01)
        # Expose out-of-range model predictions; adapter cannot silently clip.
        decoded[0,7]=.09
        self.assertAlmostEqual(posquat16_to_wire(decoded)[0,9],1.125)

    def test_invalid_rotation_and_nonfinite_pose_rejected(self):
        wire=posquat16_to_wire(self.native[0]);wire[3:9]=0
        with self.assertRaisesRegex(ValueError,'degenerate'):wire_to_posquat16(wire)
        pose=self.native.copy();pose[0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'non-finite'):native_to_umi(pose)


if __name__=='__main__':unittest.main()
