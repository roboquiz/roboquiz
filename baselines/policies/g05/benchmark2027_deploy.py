"""EE20-only model-only deployment boundary, using the native G05 inferencer.

No simulator is started here. Runtime observation images must already be RGB
arrays; recorded HDF5 image bytes are not accepted by this adapter.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info,unpack_robot_state
from scipy.spatial.transform import Rotation


def observation_state(obs):
    """Do not replace the trained past-command gripper state with measured metres."""
    command=(obs.get('additional_info') or {}).get('past_gripper_command01')
    if command is None:
        raise ValueError('EE20 v4 requires additional_info.past_gripper_command01=[left,right]')
    command=np.asarray(command,dtype=np.float32).reshape(-1)
    if command.shape!=(2,) or not np.isfinite(command).all() or ((command<0)|(command>1)).any():
        raise ValueError('Past gripper commands must be two finite normalized01 values')
    parts=[]
    for i,arm in enumerate(('left','right')):
        pose=np.asarray(obs[f'{arm}_ee_pose'],dtype=np.float32).reshape(-1)
        if pose.shape!=(7,) or not np.isfinite(pose).all():
            raise ValueError('Expected source-frame XYZ + wxyz observation pose')
        matrix=Rotation.from_quat(pose[[4,5,6,3]]).as_matrix()
        parts.extend((pose[:3],matrix[:,0],matrix[:,1],command[i:i+1]))
    return np.concatenate(parts).astype(np.float32)


class EE20Model(ModelTemplate):
    def __init__(self,model_cfg):
        self.model_cfg=model_cfg
        root=Path(__file__).resolve().parent
        for path in (root,root/'G05/src',root/'G05',root/'G05/scripts'):
            if str(path) not in sys.path:sys.path.insert(0,str(path))
        from benchmark2027_checkpoint import load_bundle
        from benchmark2027_data import split_parts,ee20_to_robodojo
        from g05.models.g05.inferencer import PolicyInferencer
        bundle=resolve_checkpoint_root(model_cfg,root/'checkpoints',policy_dir=root)
        if not (bundle/'checkpoint_manifest.json').is_file():
            raise FileNotFoundError('Pass an exact model-only checkpoint directory; no latest/best fallback')
        self.dim_info=get_robot_action_dim_info(model_cfg.get('env_cfg_type','arx_x5'))
        self.policy,self.processor,self.cfg=load_bundle(bundle,'cuda')
        self.inferencer=PolicyInferencer(self.policy,self.processor,device='cuda',action_source='fm')
        self.split_parts=split_parts;self.bridge=ee20_to_robodojo
        self.action_steps=int(model_cfg.get('action_steps',16))
        if not 1<=self.action_steps<=32:raise ValueError('action_steps must be within the native32-step chunk')
        self.reset()

    def reset(self):self._obs=None;self._obs_batch=[]
    def update_obs(self,obs):self._obs=obs
    def update_obs_batch(self,obs_list):self._obs_batch=list(obs_list)

    def _raw(self,obs,index=0):
        aliases={'cam_head':('cam_head','cam_high','cam_third_view'),
                 'cam_left_wrist':('cam_left_wrist',),'cam_right_wrist':('cam_right_wrist',)}
        images={}
        for key,candidates in aliases.items():
            view=next((obs['vision'][k] for k in candidates if k in obs['vision']),None)
            image=np.asarray(view['color'] if isinstance(view,dict) else view)
            if image.ndim!=3:raise ValueError('Policy server must hand over decoded RGB arrays')
            if image.shape[-1]==3:image=image.transpose(2,0,1)
            if image.shape[0]!=3:raise ValueError('Expected three RGB channels')
            images[key]=torch.from_numpy(np.array(image,copy=True)).to(torch.uint8)[None]
        return dict(images=images,state=self.split_parts(torch.from_numpy(observation_state(obs))[None]),
                    state_is_pad=torch.zeros(1,dtype=torch.bool),image_is_pad=torch.zeros(1,dtype=torch.bool),
                    idx=index,task=str(obs.get('instruction',obs.get('instructions',''))),frequency=25.,embodiment='robodojo_ee20')

    def _infer(self,observations):
        outputs=self.inferencer.infer([self._raw(obs,i) for i,obs in enumerate(observations)])
        chunks=[]
        for output in outputs:
            values=[]
            for key in ('left_ee_pose','left_gripper','right_ee_pose','right_gripper'):
                value=output[key]
                if isinstance(value,torch.Tensor):value=value.detach().cpu().numpy()
                if value.ndim==3:value=value[0]
                values.append(value)
            physical=np.concatenate(values,axis=-1)[:self.action_steps]
            packet=self.bridge(physical)
            packet[:,[7,15]]=np.clip(packet[:,[7,15]],0,1)
            chunks.append([unpack_robot_state(row,'ee',self.dim_info,source_type='obs') for row in packet])
        return chunks

    def get_action(self):
        if self._obs is None:raise RuntimeError('update_obs required')
        return self._infer([self._obs])[0]

    def get_action_batch(self,env_idx_list=None):
        obs=self._obs_batch
        if env_idx_list is not None:obs=[obs[i] for i in env_idx_list]
        return self._infer(obs)
