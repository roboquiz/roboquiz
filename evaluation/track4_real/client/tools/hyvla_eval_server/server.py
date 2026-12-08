"""HyVLA repeated-chunk EE service with real timestamped camera history.

The older InitialChunkAdapter remains available only to the explicit audit
entrypoint. The production CLI requires actual camera history on every request.
This module never publishes robot actions.
"""
import asyncio
import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np

from tools.openwam_eval_server.server import OpenWAMEEJSONServer
from tools.hyvla_eval_server.online import HISTORY_REQUIREMENT, validate_history, predict_online


class InitialChunkAdapter:
    """Episode-start inference only. Full online six-frame history is absent."""
    def __init__(self,policy,stats,checkpoint,device,predictor,stats_hash,load_report):
        self.policy=policy;self.stats=stats;self.device=device;self.predictor=predictor
        self.stats_hash=stats_hash;self.load_report=load_report;self._used=False
        self.last_prediction_metadata={}
        self.metadata={'representation':'eef','action_dim':20,'action_frame':'per_arm_base',
            'model_name':'hyvla','checkpoint':checkpoint,'action_horizon':3,
            'action_frame_source':'training-native per-arm base -> UMI relative wrist -> inverse UMI native per-arm base',
            'gripperSemantics':'physical metres divided by .08 to normalized opening',
            'diagnostic_only':True,'maximum_future_targets_per_reset':3,
            'online_history_supported':False,'source_training_fps':30,
            'history':'episode-start: six repetitions of the current three RGB views'}

    def reset(self):
        self.policy.reset();self._used=False;self.last_prediction_metadata={}

    def predict(self,payload):
        if self._used:
            raise RuntimeError('HyVLA diagnostic permits only one three-target chunk per reset; online history is not implemented')
        self._used=True
        result=self.predictor(self.policy,payload,self.stats,self.device)
        wire=np.asarray(result['wire'])
        if wire.shape!=(25,20) or not np.isfinite(wire).all():
            raise ValueError('expected one finite native HyVLA chunk [25,20]')
        self.last_prediction_metadata={'modelPrompt':payload['prompt'],'modelInferenceSec':result['inferenceSec'],
            'history':self.metadata['history'],'diagnosticOnly':True,'discardedSourceCurrentSlot':0,
            'sourceFutureSlots':[1,2,3],'sourceFrameDt':1/30,'weightLoad':self.load_report,
            'normalizationSha256':self.stats_hash,
            'gripperContract':'model absolute metres divided by .08 to wire fraction; bulk clipping is traced by JSON transport',
            'rawNormalizedGrippers':wire[1:4,[9,19]].tolist()}
        return wire[1:4].copy()


class OnlineAdapter:
    """A complete six-frame observation is supplied at each replan."""
    def __init__(self, policy, stats, checkpoint, device, stats_hash, load_report,
                 predictor=predict_online, seed_reset=None):
        self.policy, self.stats, self.device = policy, stats, device
        self.stats_hash, self.load_report = stats_hash, load_report
        self.predictor, self.seed_reset = predictor, seed_reset
        self.last_prediction_metadata = {}
        self.episode_id, self.last_reference = 0, None
        self.metadata = {'representation':'eef','action_dim':20,'action_frame':'per_arm_base',
            'model_name':'hyvla','checkpoint':str(checkpoint),'action_horizon':24,
            'online_history_supported':True,'diagnostic_only':False,
            'observation_history':dict(HISTORY_REQUIREMENT),
            'source_training_fps':30,'source_action_dt':1/30,
            'action_frame_source':'native base -> UMI relative wrist -> inverse UMI native base',
            'gripperSemantics':'absolute physical metres divided by .08 to normalized opening',
            'normalization_sha256':stats_hash,
            'imagePreprocessing':'six real RGB frames per camera; PIL shortedge224 bilinear then native pad224',
            'historyTiming':'physical camera timestamps, independent of deliberately slowed action playback'}

    def reset(self):
        self.policy.reset()
        if self.seed_reset is not None:
            self.seed_reset()
        self.episode_id += 1
        self.last_reference = None
        self.last_prediction_metadata = {}

    def predict(self, payload):
        if self.episode_id < 1:
            raise ValueError('reset is required before HyVLA online inference')
        provenance = validate_history(payload, self.episode_id)
        reference = provenance['referenceTimeSec']
        if self.last_reference is not None and reference <= self.last_reference:
            raise ValueError('HyVLA replan requires a newer real camera observation')
        result = self.predictor(self.policy, payload, self.stats, self.device)
        wire = np.asarray(result['wire'])
        if wire.shape != (25,20) or not np.isfinite(wire).all():
            raise ValueError('expected native HyVLA current+24 future EEF targets')
        self.last_reference = reference
        self.last_prediction_metadata = {
            'modelPrompt':payload['prompt'],'modelInferenceSec':result['inferenceSec'],
            'observationHistory':provenance,'discardedSourceCurrentSlot':0,
            'sourceFutureSlots':list(range(1,25)), 'sourceFrameDt':1/30,
            'normalizationSha256':self.stats_hash,'weightLoad':self.load_report,
            'rawNormalizedGrippers':wire[1:,[9,19]].tolist(),
            'gripperContract':'absolute metres/.08; original predictions retained before transport bounds',
            'historyTiming':'physical timestamps, not accelerated or resynthesized to match slowed execution'}
        return wire[1:].copy()


async def serve(adapter,host,port):
    from websockets.asyncio.server import serve as websocket_serve
    server=OpenWAMEEJSONServer(adapter,action_dt=1/30)
    print(f'HyVLA EEF server listening {host}:{port}; horizon={adapter.metadata["action_horizon"]}',flush=True)
    async with websocket_serve(server.handle_connection,host,port,max_size=32*1024*1024,compression=None):
        await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hy-root',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8853)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--cpu-threads',type=int,default=8)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.cpu_threads < 1:
        parser.error('invalid port or CPU thread count')
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    os.environ.setdefault('OMP_NUM_THREADS',str(args.cpu_threads))
    os.environ.setdefault('MKL_NUM_THREADS',str(args.cpu_threads))
    sys.path.insert(0,str(Path(args.hy_root).resolve()))
    import torch
    from hy_vla import HyVLA, HyVLAConfig
    from tools.hyvla_eval_server.audit import load_stats, load_real_policy
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    checkpoint = Path(args.checkpoint).resolve()
    stats, stats_hash = load_stats(checkpoint/'norm_stats.pkl')
    config = HyVLAConfig.from_pretrained(str(checkpoint),local_files_only=True)
    if (config.chunk_size,config.n_action_steps,config.use_video_encoder)!=(25,25,True):
        raise ValueError('requires real checkpoint chunk25 and native video encoder')
    started = time.monotonic()
    print(f'Loading HyVLA strict online policy {checkpoint}',flush=True)
    policy, report = load_real_policy(HyVLA,config,checkpoint)
    policy = policy.to(device=args.device,dtype=torch.bfloat16).eval()
    print(f'HyVLA strict load complete in {time.monotonic()-started:.2f}s',flush=True)
    adapter = OnlineAdapter(policy,stats,str(checkpoint),args.device,stats_hash,report,
                            seed_reset=lambda:torch.manual_seed(args.seed))
    asyncio.run(serve(adapter,args.host,args.port))


if __name__ == '__main__':
    main()
