"""CPU smoke tests use the official small model and tiny spatial latents."""
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
try:
    import torch
    from omegaconf import OmegaConf
except ImportError:
    torch=None

@unittest.skipIf(torch is None,'Install PyTorch and model dependencies for model tests')
class ModelContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from common import build_model,ROOT
        torch.set_num_threads(2)
        cls.cfg=OmegaConf.load(ROOT/'configs/threeview.yaml')
        cls.cfg.model='IRASim-S/2';cls.cfg.latent_size=[4,4];cls.cfg.video_size=[32,32]
        cls.model=build_model(cls.cfg)

    def test_20d_forward_and_backward(self):
        from common import VENDOR
        sys.path.insert(0,str(VENDOR))
        from diffusion import create_mask_diffusion
        model=self.model.train();model.zero_grad(set_to_none=True)
        x=torch.randn(1,16,4,4,4);a=torch.randn(1,15,20);t=torch.tensor([30])
        loss=create_mask_diffusion('',learn_sigma=False).training_losses(model,x,t,dict(actions=a,mask_frame_num=1))['loss'].mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.embed_state.fc1.weight.grad)
        self.assertTrue(torch.isfinite(model.embed_state.fc1.weight.grad).all())

    def test_checkpoint_roundtrip_and_7d_initialization(self):
        from common import build_model,load_initial
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'weights.pt';model=self.model
            torch.save({'ema':model.state_dict()},p)
            other=build_model(self.cfg)
            report=load_initial(other,p)
            self.assertEqual(report['skipped'],[])
            weights=model.state_dict().copy()
            weights['embed_state.fc1.weight']=weights['embed_state.fc1.weight'][:,:7]
            torch.save({'ema':weights},p)
            with self.assertRaises(ValueError):load_initial(other,p)
            report=load_initial(other,p,allow_action_reset=True)
            self.assertEqual(report['skipped'],['embed_state.fc1.weight'])

    def test_sampler_keeps_condition(self):
        from common import VENDOR
        sys.path.insert(0,str(VENDOR))
        from diffusers import AutoencoderKL,PNDMScheduler
        from sample.pipeline_trajectory2videogen import Trajectory2VideoGenPipeline
        # Tiny randomly initialized VAE, no downloaded model weights.
        vae=AutoencoderKL(in_channels=3,out_channels=3,down_block_types=('DownEncoderBlock2D',)*4,
            up_block_types=('UpDecoderBlock2D',)*4,block_out_channels=(32,32,32,32),layers_per_block=1,latent_channels=4,norm_num_groups=8)
        pipe=Trajectory2VideoGenPipeline(vae=vae,transformer=self.model.eval(),
            scheduler=PNDMScheduler.from_pretrained(str(VENDOR/'pretrained_models/scheduler')))
        pipe.set_progress_bar_config(disable=True)
        for _ in range(3):
            condition=torch.randn(1,1,4,4,4)
            with torch.inference_mode():
                video,latent=pipe(torch.randn(1,15,20),mask_x=condition,video_length=16,height=32,width=32,
                    num_inference_steps=4,guidance_scale=1.,device=torch.device('cpu'),output_type='both')
            self.assertEqual(tuple(video.shape),(1,16,3,32,32))
            self.assertTrue(torch.equal(latent[:,:1],condition))
            self.assertTrue(torch.isfinite(video).all())

if __name__=='__main__':unittest.main()
