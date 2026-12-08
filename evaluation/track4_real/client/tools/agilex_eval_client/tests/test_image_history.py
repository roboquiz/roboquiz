import base64
import unittest
from tools.agilex_eval_client.image_history import CameraHistory, CAMERAS, augment_policy_payload


def history_at(now, episode=1):
    clock=[0.]
    h=CameraHistory(episode_id=episode,clock=lambda:clock[0])
    for i in range(round(now*30)+1):
        for camera in CAMERAS:
            h.append(camera, f'{camera}:{i}'.encode(),captured=i/30,source_stamp=100+i/30)
    clock[0]=now
    images,history=h.snapshot(lambda blob,camera:base64.b64encode(blob).decode())
    return h,clock,images,history


class CameraHistoryTests(unittest.TestCase):
    def test_startup_repeats_only_first_observed_frame(self):
        _,_,images,history=history_at(.1)
        for camera,rows in history['frames'].items():
            self.assertEqual([r['firstFramePadding'] for r in rows],[True]*5+[False])
            self.assertEqual([r['capturedTimeSec'] for r in rows[:-1]],[0.]*5)
            self.assertEqual(rows[-1]['image'],images[next(k for k,v in CAMERAS.items() if v==camera)])

    def test_real_history_order_and_bounded_retention(self):
        h,_,_,history=history_at(10.)
        for camera,rows in history['frames'].items():
            self.assertFalse(any(r['firstFramePadding'] for r in rows))
            for row,target in zip(rows,[10-5*2/3,10-4*2/3,8,10-2*2/3,10-2/3,10]):
                self.assertAlmostEqual(row['capturedTimeSec'],target)
            self.assertLess(len(h.rows[next(k for k,v in CAMERAS.items() if v==camera)]),150)

    def test_gap_and_stale_current_are_rejected(self):
        h,clock,_,_=history_at(4.)
        h.rows['head']=type(h.rows['head'])(r for r in h.rows['head'] if not 1.6<r['time']<2.5)
        with self.assertRaisesRegex(RuntimeError,'missing frame'):
            h.snapshot(lambda blob,camera:blob.decode())
        clock[0]=5.
        with self.assertRaisesRegex(RuntimeError,'stale'):
            h.snapshot(lambda blob,camera:blob.decode())

    def test_non_history_readers_and_out_of_order_frames(self):
        payload={'prompt':'fold'}
        self.assertIs(augment_policy_payload(object(),payload),payload)
        h,_,_,_=history_at(1.)
        count=len(h.rows['head'])
        h.append('head',b'old',captured=.5)
        self.assertEqual(len(h.rows['head']),count)


if __name__=='__main__':unittest.main()
