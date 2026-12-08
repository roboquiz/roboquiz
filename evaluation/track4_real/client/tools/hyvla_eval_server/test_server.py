"""Diagnostic lifetime, slot selection and bulk gripper evidence tests."""
import unittest
import numpy as np
from tools.hyvla_eval_server.server import InitialChunkAdapter
from tools.openwam_eval_server.server import OpenWAMEEJSONServer


class FakePolicy:
    def reset(self):pass


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_three_future_slots_one_chunk_and_reset(self):
        calls=[]
        def predictor(policy,payload,stats,device):
            calls.append(payload['prompt'])
            wire=np.zeros((25,20));wire[:,0]=np.arange(25)/1000
            for j in (0,10):wire[:,j+3]=1;wire[:,j+7]=1
            wire[:,9]=1.1
            return dict(wire=wire,inferenceSec=.01)
        adapter=InitialChunkAdapter(FakePolicy(),{},'test','cpu',predictor,'test',{'strict':True})
        server=OpenWAMEEJSONServer(adapter,action_dt=1/30)
        payload={'type':'obs','prompt':'Fold towel','state':[0]*20,'images':{'head_camera':'test'},'return_action_chunk':True}
        chunk=await server.handle_message(payload)
        self.assertEqual(chunk['type'],'action_chunk');self.assertEqual(len(chunk['actions']),3)
        np.testing.assert_allclose(np.array(chunk['actions'])[:,0],[.001,.002,.003])
        np.testing.assert_allclose(np.array(chunk['actions'])[:,9],1)
        self.assertEqual(chunk['inferenceMetadata']['gripperClipping']['valueCount'],3)
        self.assertEqual(chunk['inferenceMetadata']['sourceFutureSlots'],[1,2,3])
        with self.assertLogs('tools.openwam_eval_server.server',level='ERROR'):
            self.assertEqual((await server.handle_message(payload))['type'],'error')
        self.assertEqual(len(calls),1)
        self.assertEqual((await server.handle_message({'type':'reset'}))['type'],'reset_ack')
        self.assertEqual((await server.handle_message(payload))['type'],'action_chunk')
        self.assertEqual(len(calls),2)


if __name__=='__main__':unittest.main()
