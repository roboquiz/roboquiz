import copy
import base64
import io
from collections import deque
import unittest
import numpy as np
from tools.agilex_eval_client.tests.test_image_history import history_at
from tools.agilex_eval_client.image_history import CAMERAS
from tools.hyvla_eval_server.online import validate_history, predict_online
from tools.hyvla_eval_server.server import OnlineAdapter
from tools.openwam_eval_server.server import OpenWAMEEJSONServer


def observation(at,episode=1,origin=.1):
    _,_,images,history=history_at(at,episode)
    state=[0.]*20
    for j in (0,10):state[j]=origin;state[j+3]=1;state[j+7]=1
    return {'type':'obs','prompt':'Fold towel','state':state,
            'images':{CAMERAS[k]:v for k,v in images.items()},
            'observation_history':history,'return_action_chunk':True}


class Policy:
    def reset(self):pass


class OnlineTests(unittest.IsolatedAsyncioTestCase):
    def test_native_batch_contains_six_actual_images_and_current_chunk_reference(self):
        try:
            import torch
            import torchvision
        except ImportError:
            self.skipTest('native tensor preprocessing requires torch/torchvision')
        from PIL import Image
        payload=observation(4.,origin=.1)
        expected=[]
        for i in range(6):
            image=Image.new('RGB',(1280,720),(20*(i+1),0,0));out=io.BytesIO();image.save(out,format='PNG')
            blob=base64.b64encode(out.getvalue()).decode()
            expected.append(20*(i+1)/255)
            for camera,rows in payload['observation_history']['frames'].items():
                rows[i]['image']=blob
                if i==5:payload['images'][camera]=blob
        case=self
        class NativePolicy:
            def __init__(self):self._action_queue=deque([torch.ones(1,20)])
            def select_action(self,feed):
                case.assertFalse(self._action_queue)
                for key in ['observation.images.top_head','observation.images.hand_left','observation.images.hand_right']:
                    case.assertEqual(tuple(feed[key].shape),(1,6,3,224,398))
                    np.testing.assert_allclose(feed[key][0,:,0,0,0].float().numpy(),expected,atol=.002)
                self._action_queue.extend([torch.zeros(1,20) for _ in range(24)])
                return torch.zeros(1,20)
        stats={'qpos_mean':np.zeros(20),'qpos_std':np.ones(20),
               'action_mean':np.zeros((25,20)),'action_std':np.ones((25,20))}
        for j in (0,10):stats['action_mean'][:,j+3]=1;stats['action_mean'][:,j+7]=1
        policy=NativePolicy()
        first=predict_online(policy,payload,stats,'cpu')
        np.testing.assert_allclose(first['wire'][:,0],.1)
        payload['state'][0]=.2
        second=predict_online(policy,payload,stats,'cpu')
        np.testing.assert_allclose(second['wire'][:,0],.2)
        self.assertFalse(policy._action_queue)
        self.assertFalse(torch.cuda.is_initialized())

    def test_history_validation_rejects_reordering_future_and_fake_padding(self):
        good=observation(4.)
        self.assertEqual(validate_history(good,1)['episodeId'],1)
        for mutation in ['order','future','padding','wrongcurrent','episode']:
            bad=copy.deepcopy(good);row=bad['observation_history']['frames']['head_camera'][2]
            if mutation=='order':row['targetTimeSec']+=1
            elif mutation=='future':row['capturedTimeSec']+=.3
            elif mutation=='padding':row['firstFramePadding']=True
            elif mutation=='wrongcurrent':bad['images']['head_camera']='different'
            else:bad['observation_history']['episodeId']=2
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):validate_history(bad,1)

    async def test_repeated_chunks_use_new_observations_and_reset_history(self):
        calls=[]
        def predict(policy,payload,stats,device):
            calls.append(payload['state'][0])
            wire=np.tile(payload['state'],(25,1));wire[:,0]+=np.arange(25)*.001
            wire[:,9]=-.01
            return {'wire':wire,'inferenceSec':.01}
        adapter=OnlineAdapter(Policy(),{},'checkpoint','cpu','stats',{'strict':True},predictor=predict)
        server=OpenWAMEEJSONServer(adapter,action_dt=1/30)
        await server.handle_message({'type':'reset'})
        for at,origin in [(.1,.1),(4.,.2)]:
            result=await server.handle_message(observation(at,origin=origin))
            self.assertEqual(result['type'],'action_chunk');self.assertEqual(len(result['actions']),24)
            self.assertAlmostEqual(result['actions'][0][0],origin+.001)
            self.assertEqual(result['inferenceMetadata']['gripperClipping']['valueCount'],24)
            self.assertNotIn('image',result['inferenceMetadata']['observationHistory']['frames']['head_camera'][0])
        self.assertEqual(calls,[.1,.2])
        with self.assertLogs('tools.openwam_eval_server.server',level='ERROR'):
            self.assertEqual((await server.handle_message(observation(4.)))['type'],'error')
        await server.handle_message({'type':'reset'})
        with self.assertLogs('tools.openwam_eval_server.server',level='ERROR'):
            self.assertEqual((await server.handle_message(observation(.1,episode=1)))['type'],'error')
        await server.handle_message({'type':'reset'})
        self.assertEqual((await server.handle_message(observation(.1,episode=3)))['type'],'action_chunk')


if __name__=='__main__':unittest.main()
