"""Bounded launch-contract checks using existing metadata; never launch training."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

POLICY = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("benchmark2027_openwam_launch", POLICY / "benchmark2027_train.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)
DATA = Path((os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT", "./data")))
OFFICIAL_STATS = "./runs"
CURATED_STATS = "./checkpoints/training"


def inputs(curated=False):
    args = SimpleNamespace(bench_name="RoboDojo", ckpt_name="contract_check", env_cfg_type="arx_x5",
                           action_type="ee", seed=0, gpu_id="0,1,2,3,4,5,6,7", num_gpus=None)
    name = ("pi05_ee20_curated25_clean100_control25hz_gripper01_20261010_v4" if curated
            else "pi05_ee20_official26_lerobot_v1")
    env = dict(OPENWAM_DATA_FORMAT="benchmark2027_ee20", OPENWAM_DRY_RUN="1",
               OPENWAM_DATASET_DIR=str(DATA / name),
               OPENWAM_NORMALIZATION_STATS_PATH=CURATED_STATS if curated else OFFICIAL_STATS,
               OPENWAM_OUTPUT_DIR=f"./checkpoints/training",
               NNODES="2", NODE_RANK="0", MASTER_ADDR="127.0.0.1")
    return args, env


@pytest.mark.parametrize("curated,episodes", [(False, 2600), (True, 2500)])
def test_real_metadata_dry_run_has_correct_source_native_trainer_and_batch(curated, episodes):
    args, env = inputs(curated)
    plan, command, runtime = launch.prepare_launch(args, env)
    assert plan["episodes"] == episodes
    assert plan["effective_batch"] == 256 and plan["internal_action_dim"] == 80
    assert plan["physical_action_dim"] == 20
    assert plan["checkpoint_steps"] == list(range(5000, 60001, 5000))
    assert plan["optimizer_resume_supported"] is False
    assert plan["color_jitter"]==dict(enabled=True,brightness=.2,contrast=.2,saturation=.2,hue=0.)
    assert plan["color_jitter_active_in_reader"] and plan["augmentation_train_only"]
    assert plan["whole_layer_recompute"] and plan["initialize_model_on_cpu"]
    assert Path(plan["openwam_file"]).is_relative_to(POLICY / "OpenWAM")
    assert command[:2] == ["bash", str(POLICY / "OpenWAM/scripts/train.sh")]
    assert runtime["PYTHONPATH"].split(os.pathsep)[0] == str(POLICY / "OpenWAM")
    assert runtime["SOURCE_COMMIT"] == plan["source_commit"] and len(plan["source_commit"]) == 40
    assert plan["training_started"] is False
    assert not Path(plan["output_path"]).exists()


def test_global_batch_mismatch_is_rejected_before_launch():
    args, env = inputs()
    env["NNODES"] = "1"
    with pytest.raises(ValueError, match="Effective batch mismatch"):
        launch.prepare_launch(args, env)


def test_optimizer_state_save_override_is_rejected():
    args, env = inputs()
    env["OPENWAM_TRAIN_OVERRIDES"] = "training.save_full_states_for_resume=true"
    with pytest.raises(ValueError, match="save_full_states_for_resume"):
        launch.prepare_launch(args, env)


def test_cross_population_normalization_is_rejected():
    args, env = inputs(curated=True)
    env["OPENWAM_NORMALIZATION_STATS_PATH"] = OFFICIAL_STATS
    with pytest.raises(ValueError):
        launch.prepare_launch(args, env)


def test_shell_dispatch_dry_run_creates_no_output():
    args, overrides = inputs()
    env = os.environ.copy()
    for key in ("OPENWAM_ROOT", "OPENWAM_TRAIN_OVERRIDES", "OPENWAM_RESUME_CKPT_PATH", "SOURCE_COMMIT", "ROBODOJO_SOURCE_COMMIT"):
        env.pop(key, None)
    env.update(overrides, OPENWAM_PYTHON=sys.executable)
    result = subprocess.run(["bash", str(POLICY / "train.sh"), "RoboDojo", "contract_check",
                             "arx_x5", "ee", "0", args.gpu_id],
                            cwd=POLICY, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    plan = json.loads(result.stdout.splitlines()[-1])
    assert plan["mode"] == "dry_run" and plan["training_started"] is False
    assert not Path(overrides["OPENWAM_OUTPUT_DIR"]).exists()

def test_stale_source_identity_is_rejected():
    args, env = inputs()
    env["SOURCE_COMMIT"] = "0" * 40
    with pytest.raises(ValueError, match="SOURCE_COMMIT"):
        launch.prepare_launch(args, env)


def test_disabling_color_augmentation_is_rejected():
    args,env=inputs()
    env["OPENWAM_TRAIN_OVERRIDES"]="dataloader.color_jitter.enabled=false"
    with pytest.raises(ValueError,match="Color jitter"):
        launch.prepare_launch(args,env)


def test_native_color_jitter_is_clip_consistent_train_only_and_label_preserving():
    import random
    import numpy as np
    from PIL import Image
    sys.path.insert(0,str(POLICY/"OpenWAM"))
    from openwam.dataloader.transforms.video import VideoColorJitter
    random.seed(0)
    source=np.tile(np.array([80,120,160],dtype=np.uint8),(16,16,1))
    frame=Image.fromarray(source)
    action=np.arange(20,dtype=np.float32)
    mask=np.ones(20,dtype=bool)
    jitter=VideoColorJitter(brightness=.2,contrast=.2,saturation=.2,hue=0.)
    result=jitter.apply(dict(video=[frame.copy() for _ in range(9)],action=action,action_mask=mask))
    assert not np.array_equal(np.asarray(result["video"][0]),source)
    for other in result["video"][1:]:
        np.testing.assert_array_equal(np.asarray(other),np.asarray(result["video"][0]))
    assert result["action"] is action and result["action_mask"] is mask
    jitter.eval()
    original=[frame.copy() for _ in range(9)]
    result=jitter.apply(dict(video=original,action=action,action_mask=mask))
    for other in result["video"]:
        np.testing.assert_array_equal(np.asarray(other),source)


def test_foundation_tokenizer_is_relayed_before_deploy_validation(tmp_path, monkeypatch):
    """A self-contained Foundation ckpt has no live Wan model_path."""
    from omegaconf import OmegaConf
    from openwam.train.openwam_trainer import OpenWAMTrainer
    from openwam.model.video_backbone.wan.component_specs import save_video_backbone_deploy_assets

    source = tmp_path / "foundation"
    tokenizer = source / "tokenizer/google/umt5-xxl"
    tokenizer.mkdir(parents=True)
    (tokenizer / "tokenizer.json").write_text("{}")
    output = tmp_path / "new_run"
    cfg = OmegaConf.create({
        "training": {"output_path": str(output), "exact_output_path": True},
        "model": {"video_backbone": {
            "model_path": None,
            "tokenizer": {"subdir": "tokenizer/google/umt5-xxl"},
        }},
    })
    trainer = OpenWAMTrainer.__new__(OpenWAMTrainer)
    trainer.cfg = cfg
    trainer.accelerator = SimpleNamespace(is_main_process=True)
    trainer._ckpt_source_dir = str(source)
    trainer.dataset = None
    trainer.architecture = SimpleNamespace(
        save_assets_for_deployment=save_video_backbone_deploy_assets
    )
    monkeypatch.setattr("torch.distributed.broadcast_object_list", lambda values, src: None)
    created, resume = trainer.setup_output_dir(debug=False, resume_path=None)
    assert created == str(output) and resume is None
    assert (output / "tokenizer/google/umt5-xxl/tokenizer.json").read_text() == "{}"
    assert (output / "config.yaml").is_file()
