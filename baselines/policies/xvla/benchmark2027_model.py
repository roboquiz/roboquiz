"""EE20 deployment boundary for native X-VLA; server-decoded RGB only."""
from pathlib import Path
import json
import numpy as np
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import candidate_checkpoint_roots
from XPolicyLab.utils.process_data import get_robot_action_dim_info


class EE20Model(ModelTemplate):
    def __init__(self, model_cfg):
        import torch
        from .benchmark2027 import strict_load
        from .benchmark2027_data import EE20Normalizer,EE20Processor,rotation_layout_from_contract
        from .xvla.models.processing_xvla import XVLAProcessor
        self.cfg=dict(model_cfg)
        self.info=get_robot_action_dim_info(self.cfg.get('env_cfg_type') or 'arx_x5')
        if (self.cfg.get('env_cfg_type') or 'arx_x5')!='arx_x5' or self.cfg.get('action_type')!='ee' or self.info['ee_dim']!=[1,1] or len(self.info['arm_dim'])!=2:
            raise ValueError('Prepared EE20 requires dual ARX5 EE control')
        policy=Path(__file__).resolve().parent
        roots=candidate_checkpoint_roots(self.cfg,policy/'checkpoints',policy_dir=policy,
                                         explicit_keys=('checkpoint_path','model_path'))
        root=next((Path(p) for p in roots if (Path(p)/'ee20_contract.json').is_file()),None)
        if root is None:raise FileNotFoundError('Explicit self-contained EE20 model-only checkpoint required')
        contract=json.loads((root/'ee20_contract.json').read_text())
        if contract['format']!='EE20 absolute column-major rot6D' or contract['physical_dim']!=20 or contract['relative_actions']:
            raise ValueError('Wrong action representation')
        self.model,self.identity=strict_load(root)
        self.device=torch.device(self.cfg.get('device','cuda'))
        self.model.to(self.device).eval()
        self.bridge=EE20Processor(XVLAProcessor.from_pretrained(root,local_files_only=True),
            EE20Normalizer(root/'normalization_stats.json',contract['normalization_sha256']),False,contract['domain_id'],
            model_rotation_layout=rotation_layout_from_contract(contract))
        self.execute_steps=int(self.cfg.get('execute_steps',10))
        if not 0<self.execute_steps<=self.model.num_actions:raise ValueError('execute_steps outside native chunk')
        self.reset()

    def reset(self):
        self.obs={};self.latest=[]

    def update_obs(self,obs):self.update_obs_batch([obs])

    def update_obs_batch(self,obs_list):
        self.latest=[]
        for i,obs in enumerate(obs_list):
            index=obs.get('env_idx',i);self.obs[index]=obs;self.latest.append(index)

    def _predict(self,index):
        import torch
        from scipy.spatial.transform import Rotation
        from .benchmark2027_data import ee20_to_robodojo
        from .benchmark2027_inference import fixed_fp32_inference
        obs=self.obs[index]
        state_dict=obs['state']
        state=[]
        for arm in ('left','right'):
            pose=np.asarray(state_dict[f'{arm}_ee_pose'],dtype=np.float32)
            gripper=np.asarray(state_dict[f'{arm}_ee_joint_state'],dtype=np.float32)
            if pose.shape!=(7,) or gripper.shape!=(1,):
                raise ValueError('EE20 observation requires xyz+wxyz pose and one gripper')
            quat=pose[3:7]
            if not np.isfinite(pose).all() or not np.isfinite(gripper).all() or np.linalg.norm(quat)<1e-8:
                raise ValueError('Invalid EE20 state or wxyz quaternion')
            rot=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()
            state.extend([pose[:3],rot[:,0],rot[:,1],gripper])
        images=[]
        for aliases in [('cam_head','cam_high'),('cam_left_wrist','left_wrist'),('cam_right_wrist','right_wrist')]:
            key=next((k for k in aliases if k in obs['vision']),None)
            if key is None:raise KeyError(aliases)
            image=np.asarray(obs['vision'][key]['color'])
            if image.ndim!=3 or image.shape[-1]!=3 or image.dtype!=np.uint8:raise ValueError('Expected decoded HWC uint8 RGB')
            images.append(image)
        text=obs.get('instruction',obs.get('instructions',self.cfg.get('task_name')))
        batch={k:v.to(self.device) for k,v in self.bridge.observation(images,np.concatenate(state),text).items()}
        with fixed_fp32_inference():
            action=self.model.generate_actions(**batch,steps=int(self.cfg.get('steps',10)))
        physical=self.bridge.physical_actions(action.float().cpu().numpy())[0,:self.execute_steps]
        physical[:,[9,19]]=np.clip(physical[:,[9,19]],0,1)
        converted=ee20_to_robodojo(physical)
        return [
            dict(left_ee_pose=row[:7],left_ee_joint_state=row[7:8],
                 right_ee_pose=row[8:15],right_ee_joint_state=row[15:16])
            for row in converted
        ]

    def get_action(self,**kwargs):return self._predict(self.latest[0])
    def get_action_batch(self,env_idx_list=None,**kwargs):
        return [self._predict(i) for i in (self.latest if env_idx_list is None else env_idx_list)]
