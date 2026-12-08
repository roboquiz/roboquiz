"""Resident official Motus checkpoint adapted to the native branch ACWM contract."""
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from pyrualean_full.acwm_api import CAMS, capability
from pyrualean_full.decision_replay.common import read, require, verify


class MotusBranchBackend:
    def __init__(self, options):
        import torch
        from acwm_eval.multibaseline_replay_v3 import AnyPos, Motus
        from .branch_forecast_service import verify_platform_device

        source = verify(options["source_config"])
        config = read(source["path"])
        identity = config["checkpoint_identity"]
        verify({"path": config["checkpoint"], "sha256": identity["sha256"]})
        device=verify_platform_device()
        torch.set_num_threads(2)
        self.torch = torch
        self.seed = config["seed"]
        self.motus = Motus(config, [{"instruction": instruction} for instruction in options["instructions"]], None)
        self.feedback = AnyPos(config)
        self.state = {}
        self.capabilities = capability("motus-step40000-" + identity["sha256"][:12], 1, range(4,33,4),
            dict(checkpoint_sha256=identity["sha256"], strict_load=self.motus.audit, seed=self.seed, device=device,
                 recursive_feedback="AnyPos generated RGB pose with past applied gripper command"))

    def predict(self, payload, metadata):
        from evaluation.acwm_closed_loop.ctrlworld_pi05_contract import generated_feedback_state

        started = time.monotonic()
        head, left, right = [
            np.asarray(Image.fromarray(payload[c][-1]).resize(size,Image.Resampling.BILINEAR))
            for c,size in zip(CAMS, ((320,256),(160,128),(160,128)),strict=True)
        ]
        rgb = np.concatenate((head, np.concatenate((left,right),axis=1)),axis=0)
        actions = payload["actions"]
        sequence = (metadata["snapshot_hash"], metadata["base_plan_id"])
        window = metadata["window_index"]
        if window:
            require(sequence in self.state and self.state[sequence][0] == window-1,
                    "Missing previous Motus AnyPos prediction state")
            _, state, previous = self.state[sequence]
            require(np.array_equal(rgb,previous),"Motus recursive RGB does not match its previous native prediction")
        else:
            state = payload["history_state"][-1]
        with self.torch.inference_mode(), self.torch.autocast("cuda",dtype=self.torch.bfloat16):
            frames = self.motus.predict(rgb,state,actions,metadata["instruction"],self.seed)
        poses = self.feedback(frames)
        next_state = generated_feedback_state(poses[-1],actions[31,[9,19]],
                    state_source="AnyPos_generated_RGB_pose_plus_past_applied_gripper_command")
        if len(self.state)>64:
            self.state.pop(next(iter(self.state)))
        self.state[sequence] = (window,next_state,frames[-1].copy())
        return dict(zip(CAMS,(frames[:,:256],frames[:,256:,:160],frames[:,256:,160:]))),dict(
            seconds=time.monotonic()-started,checkpoint_sha256=self.capabilities["audit"]["checkpoint_sha256"],
            state_source="previous_generated_AnyPos" if window else "live_measured_EE20", inference_seed=self.seed)
