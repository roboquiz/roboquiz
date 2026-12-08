"""Inference-only, process-scoped deterministic kernel selection; training is untouched."""
from contextlib import contextmanager
import json,threading
_LOCK=threading.RLock()

def _config_key(config):
    return (getattr(config,'num_warps',0) or 0,getattr(config,'num_stages',0) or 0,json.dumps(config.kwargs,sort_keys=True,default=str))

@contextmanager
def fixed_triton_configs(plan):
    from triton.runtime.autotuner import Autotuner
    with _LOCK:
        original=Autotuner.run
        def fixed_run(tuner,*args,**kwargs):
            previous=tuner.configs
            tuner.nargs=dict(zip(tuner.arg_names,args))
            candidates=sorted(tuner.prune_configs(kwargs) if len(previous)>1 else previous,key=_config_key)
            if not candidates:raise RuntimeError('No legal Triton config after native pruning')
            try:
                for candidate in candidates:
                    tuner.configs=[candidate]
                    try:
                        result=original(tuner,*args,**kwargs)
                    except Exception as error:
                        if type(error).__name__ in {'OutOfResources','CompileTimeAssertionFailure','PTXASError'}:
                            continue
                        raise
                    name=getattr(tuner.base_fn,'__name__',type(tuner.base_fn).__name__)
                    entry=json.dumps(dict(kernel=name,kwargs=candidate.kwargs,num_warps=candidate.num_warps,num_stages=candidate.num_stages),sort_keys=True,default=str)
                    plan[entry]=plan.get(entry,0)+1
                    return result
                raise RuntimeError('All natively pruned Triton configs rejected compilation/resources')
            finally:
                tuner.configs=previous
        Autotuner.run=fixed_run
        try:yield
        finally:Autotuner.run=original

def prepare_inference_model(model,backend='pinned_fla'):
    if backend not in ('pinned_fla','torch_reference'):
        raise ValueError(f'Unsupported verified inference backend: {backend}')
    replaced=0
    if backend=='torch_reference':
        from g05.models.g05.qwen35.gated_deltanet import (
            torch_chunk_gated_delta_rule,torch_recurrent_gated_delta_rule,
            torch_causal_conv1d_update,Qwen3_5RMSNormGated)
        for module in model.modules():
            if not hasattr(module,'chunk_gated_delta_rule'):continue
            module.chunk_gated_delta_rule=torch_chunk_gated_delta_rule
            module.recurrent_gated_delta_rule=torch_recurrent_gated_delta_rule
            module.causal_conv1d_fn=None
            module.causal_conv1d_update=torch_causal_conv1d_update
            old=module.norm
            reference=Qwen3_5RMSNormGated(module.head_v_dim,eps=old.eps).to(device=old.weight.device,dtype=old.weight.dtype)
            reference.load_state_dict(old.state_dict(),strict=True);reference.train(old.training)
            module.norm=reference;replaced+=1
        if replaced!=18:raise ValueError(f'Unexpected reference GDN layer count: {replaced}')
    original=getattr(model,'_g05_original_predict_action',model.predict_action)
    model._g05_original_predict_action=original
    def predict(*args,**kwargs):
        plan={}
        with fixed_triton_configs(plan):
            result=original(*args,**kwargs)
        if backend=='pinned_fla' and not plan:raise RuntimeError('Pinned inference did not intercept any Triton autotuner calls')
        model.g05_last_inference_kernel_plan=plan
        return result
    model.predict_action=predict
    model.g05_inference_backend=backend
    model.g05_reference_layers=replaced
    return model
