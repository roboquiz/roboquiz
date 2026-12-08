"""Run the pinned official DCP converter with a local processor and Wan VAE."""
import os
import runpy
from cosmos_integration.compat import bundled_cosmos_processor
import cosmos_framework.inference.common.public_model_config as public

original = public.build_public_model_config
def configured(model_config):
    cfg = original(model_config)
    cfg['config']['tokenizer']['vae_path'] = os.environ['MIX_VAE_PATH']
    cfg['config']['tokenizer']['bucket_name'] = ''
    return cfg
public.build_public_model_config = configured
with bundled_cosmos_processor(os.environ['MIX_HF_PATH']):
    runpy.run_module('cosmos_framework.scripts.convert_model_to_dcp',run_name='__main__')
