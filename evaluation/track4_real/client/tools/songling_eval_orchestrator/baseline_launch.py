"""Fixed registry launcher for the A800; never imports ROS or publishes actions."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.songling_eval_orchestrator.model_catalog import (
    _SPECS, _path_allowed, REMOTE_BMK, CKP_ROOT, LING_RUN, LING_CUDNN_LIB,
    xvla_training_metadata, xvla_processor_path, fastwam_training_run, pi05_asset_id, policy_family,
)


def launch_spec(model_id, checkpoint, device, port, runtime_root, environ=None):
    """Return argv/environment/cwd without starting a model, for preflight/tests."""
    if model_id not in _SPECS or not _path_allowed(model_id, checkpoint):
        raise ValueError('Checkpoint is not inside the selected reviewed training run')
    if not re.fullmatch(r'cuda:\d+', device) or not 1 <= int(port) <= 65535:
        raise ValueError('Expected device cuda:N and port1..65535')
    spec=_SPECS[model_id];runtime_root=str(Path(runtime_root));env=dict(os.environ if environ is None else environ)
    executable=spec['python'];extra=[];cwd=runtime_root
    if policy_family(model_id)=='openwam':
        snapshot=Path(REMOTE_BMK+'/openwam_eval_runtime_20261112/.deployment/original_process.json')
        if snapshot.is_file():
            old=json.loads(snapshot.read_text());env=dict(old.get('environment',env))
            executable=old.get('executable',executable);cwd=old.get('cwd',spec['source'])
        module='tools.openwam_eval_server.server'
        args=['--openwam-root',spec['source'],'--ckpt-dir',str(Path(checkpoint).parent),
              '--ckpt-name',Path(checkpoint).name,'--device','cuda:0']
    elif model_id=='pi05':
        module='tools.pi05_eval_server.server'
        args=['--openpi-root',spec['source'],'--checkpoint',checkpoint,
              '--config-name','pi05_robomind_real3_full','--asset-id',pi05_asset_id(checkpoint),
              '--num-inference-steps','10']
        env['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
    elif model_id=='fastwam':
        module='tools.fastwam_eval_server.server'
        training_run=fastwam_training_run(checkpoint)
        args=['--source',spec['source'],'--checkpoint',checkpoint,'--config',training_run+'/config.yaml',
              '--stats',training_run+'/dataset_stats.json','--pretrained-base',CKP_ROOT+'/pretrained/fastwam',
              '--fastwam-assets',training_run+'/assets','--text-cache',training_run+'/text_embeds',
              '--device','cuda:0','--num-inference-steps','10']
        extra=[REMOTE_BMK+'/all_models_audit_20261114/runtime/deps']
    elif model_id=='hyvla':
        module='tools.hyvla_eval_server.server'
        args=['--hy-root',spec['source'],'--checkpoint',checkpoint,'--device','cuda:0']
        extra=[REMOTE_BMK+'/all_models_audit_20261114/hyvla_extra_deps']
    elif model_id=='xvla':
        module='tools.xvla_eval_server.server'
        args=['--xvla-root',spec['source'],'--ckpt-dir',checkpoint,
              '--processor-path',xvla_processor_path(checkpoint),
              '--training-metadata',xvla_training_metadata(checkpoint),
              '--device','cuda:0']
    else:
        module='tools.lingbot_eval_server.server'
        args=['--source',spec['source'],'--checkpoint',checkpoint,
              '--base-assets','/mnt/gyc_ckp/benchmark2027/checkpoints/derived/real_baseline_assets_20261101/qwen25_vl_3b',
              '--stats','/mnt/gyc_ckp/benchmark2027/data/generated/robomind_real3_20261101/lingbot_vla_norm_stats.json',
              '--training-config',LING_RUN+'/lingbotvla_cli.yaml','--device','cuda:0']
        extra=[REMOTE_BMK+'/all_models_audit_20261114/ling_overlay',
               REMOTE_BMK+'/all_models_audit_20261114/ling_fix',
               '/mnt/gyc_ckp/benchmark2027/runtime/caches/lingbot_vla_real_overlay_20261101']
        # The root Python image on4090 contains inconsistent cuDNN components.
        # Use exactly the coherent existing library set tested with this model;
        # this environment is private to the new Ling process, never global.
        env['LD_PRELOAD']=LING_CUDNN_LIB+'/libcudnn.so.9'
        env['LD_LIBRARY_PATH']=LING_CUDNN_LIB+':'+env.get('LD_LIBRARY_PATH','/usr/local/nvidia/lib:/usr/local/nvidia/lib64')
        env['LINGBOT_CUDNN_LIBRARY']=LING_CUDNN_LIB
        env['LINGBOT_EXPECTED_CUDNN_VERSION']='90701'
    env.update(CUDA_VISIBLE_DEVICES=device.split(':')[1],PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',
               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    env['PYTHONPATH']=os.pathsep.join([runtime_root]+extra+([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    return [executable,'-m',module,*args,'--host','127.0.0.1','--port',str(port)],env,cwd


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root',required=True);parser.add_argument('--model-id',choices=list(_SPECS),required=True)
    parser.add_argument('--ckpt-dir',required=True);parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--port',type=int,required=True)
    args=parser.parse_args()
    command,env,cwd=launch_spec(args.model_id,args.ckpt_dir,args.device,args.port,args.runtime_root)
    if not Path(args.ckpt_dir).exists():parser.error('Checkpoint is unavailable')
    if not Path(command[0]).is_file():parser.error('Model Python environment is unavailable')
    os.chdir(cwd)
    os.execve(command[0],command,env)


if __name__=='__main__':main()
