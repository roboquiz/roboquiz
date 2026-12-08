import sys
import types
import unittest
from unittest.mock import patch
from tools.openwam_eval_server import server


class CheckpointIdentityTests(unittest.TestCase):
    def test_selected_weight_filename_is_exposed_in_ping_metadata(self):
        adapter=types.SimpleNamespace(metadata={'checkpoint':'/tmp/run'},shutdown=lambda:None)
        native=types.ModuleType('openwam.deploy.server')
        native._load_deploy_yaml=lambda path:{}
        native.build_server_from_config=lambda *args:object()
        async def fake_serve(instance,*args):
            self.assertEqual(instance.metadata['checkpoint'],'/tmp/run/checkpoint_step_123.safetensors')
            self.assertEqual(instance.metadata['checkpoint_file'],instance.metadata['checkpoint'])
            self.assertEqual(instance.metadata['checkpoint_dir'],'/tmp/run')
        with patch.dict(sys.modules,{'openwam':types.ModuleType('openwam'),'openwam.deploy':types.ModuleType('openwam.deploy'),'openwam.deploy.server':native}), \
             patch('tools.openwam_eval_server.adapter.OpenWAMChunkAdapter',return_value=adapter), \
             patch.object(server,'serve',fake_serve):
            oldpath=list(sys.path)
            try:server.main(['--openwam-root','/tmp/source','--ckpt-dir','/tmp/run','--ckpt-name','checkpoint_step_123.safetensors'])
            finally:sys.path[:]=oldpath


if __name__=='__main__':unittest.main()
