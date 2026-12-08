"""No-MEM Joint14 model-only inference boundary for XPolicyLab."""
from pathlib import Path
import numpy as np

from XPolicyLab.utils.checkpoint_resolver import candidate_checkpoint_roots
from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state, unpack_robot_state
from XPolicyLab.model_template import ModelTemplate

POLICY = Path(__file__).resolve().parent


class Joint14Model(ModelTemplate):
    def __init__(self, model_cfg):
        from .benchmark2027_train import load_model, load_processor
        from .benchmark2027_joint14 import Joint14Processor
        from .model import _as_bool
        self.model_cfg=model_cfg
        self.action_type="joint"
        self.env_cfg_type=model_cfg.get("env_cfg_type") or "arx_x5"
        if model_cfg.get("action_type")!="joint" or self.env_cfg_type!="arx_x5":
            raise ValueError("Joint14 profile requires arx_x5/action_type=joint")
        if _as_bool(model_cfg.get("history_enabled"),default=False):
            raise ValueError("This Joint14 fine-tuning contract has MEM disabled")
        if model_cfg.get("model_action_mode","absolute")!="absolute":
            raise ValueError("Joint14 fine-tuning uses absolute actions")
        self.robot_action_dim_info=get_robot_action_dim_info(self.env_cfg_type)
        self.action_dim=sum(self.robot_action_dim_info["arm_dim"])+sum(self.robot_action_dim_info["ee_dim"])
        if self.robot_action_dim_info["arm_dim"]!=[6,6] or self.robot_action_dim_info["ee_dim"]!=[1,1]:
            raise ValueError("Joint14 contract requires dual ARX5 6+1 per arm")
        if model_cfg.get("action_dim") is not None and int(model_cfg["action_dim"])!=14:
            raise ValueError("Launcher joint action width must be14")
        checked=[];root=None
        for path in candidate_checkpoint_roots(model_cfg,POLICY/"checkpoints",policy_dir=POLICY,
                                               explicit_keys=("model_path","checkpoint_path","ckpt_path")):
            path=Path(path);checked.append(str(path))
            if (path/"joint14_contract.json").is_file() and (path/"model.safetensors").is_file():
                root=path;break
        if root is None:
            raise FileNotFoundError("A Joint14 model-only checkpoint is required: "+str(checked))
        # Validate saved action/MEM contract before allocating the full model.
        self.bridge=Joint14Processor.from_pretrained(load_processor(root),root)
        self.model,self.identity=load_model(root,dtype="bfloat16",training=False)
        self.model=self.model.cuda().eval()
        self.action_steps=int(model_cfg.get("action_steps") or 10)
        if not 0<self.action_steps<=50:
            raise ValueError("action_steps must be within1..50")
        self.diffusion_noise_seed=model_cfg.get("diffusion_noise_seed")
        self.reset()

    def update_obs(self,obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self,obs_list):
        scopes={obs.get("evaluation_id") for obs in obs_list}
        if len(scopes)!=1:
            raise ValueError("A Joint14 batch must have a single evaluation scope")
        scope=next(iter(scopes));keys=[]
        for fallback,obs in enumerate(obs_list):
            key=(scope,obs.get("env_idx",fallback))
            self._observations[key]=obs;keys.append(key)
        self._latest_by_scope[scope]=keys;self._latest_scope=scope

    def _predict(self,key):
        import torch
        from .model import _extract_rgb_image
        obs=self._observations[key]
        state=pack_robot_state(obs,"joint",self.robot_action_dim_info)
        images=[_extract_rgb_image(obs,k) for k in ["images_1","images_2","images_3"]]
        instruction=obs.get("instruction",obs.get("instructions",self.model_cfg.get("task_name")))
        if isinstance(instruction,(list,tuple)):
            instruction=instruction[0] if instruction else None
        if not isinstance(instruction,str) or not instruction.strip():
            raise ValueError("Natural language instruction is required")
        batch={k:v.cuda() for k,v in self.bridge.observation(images,state,instruction).items()}
        batch["action_mask"]=torch.zeros(1,50,32,device="cuda",dtype=torch.bool)
        batch["action_mask"][...,:14]=True
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
            pred=self.model.inference_action(**batch,diffusion_steps=10,
                                             diffusion_noise_seed=self.diffusion_noise_seed)
        physical=self.bridge.normalizer.denormalize(pred.float().cpu().numpy())[0,:self.action_steps]
        if physical.shape[-1]!=14 or not np.isfinite(physical).all():
            raise ValueError("Nonfinite or malformed Joint14 model output")
        return unpack_robot_state(physical,"joint",self.robot_action_dim_info)

    def get_action(self,evaluation_id=None):
        if isinstance(evaluation_id, dict):
            evaluation_id = evaluation_id.get("evaluation_id")
        scope=self._latest_scope if evaluation_id is None else evaluation_id
        return self._predict(self._latest_by_scope[scope][0])

    def get_action_batch(self,env_idx_list=None,evaluation_id=None):
        if isinstance(env_idx_list, dict):
            payload = env_idx_list
            evaluation_id = payload.get("evaluation_id", evaluation_id)
            env_idx_list = payload.get("env_idx_list")
        scope=self._latest_scope if evaluation_id is None else evaluation_id
        keys=self._latest_by_scope[scope] if env_idx_list is None else [(scope,i) for i in env_idx_list]
        return [self._predict(key) for key in keys]

    def reset(self,evaluation_id=None):
        if evaluation_id is None:
            self._observations={};self._latest_by_scope={};self._latest_scope=None
        else:
            self._observations={k:v for k,v in self._observations.items() if k[0]!=evaluation_id}
            self._latest_by_scope.pop(evaluation_id,None)

    def reset_evaluation(self, scope):
        evaluation_id = scope.get("evaluation_id")
        if not evaluation_id:
            raise ValueError("evaluation_id is required to reset the Joint14 evaluation")
        self.reset(evaluation_id=str(evaluation_id))
