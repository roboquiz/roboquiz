"""Unit tests for the Track 2 unified offline evaluation CLI."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn

from acwm_eval import evaluate_cli


def _write_mp4(path: Path, frames: np.ndarray, fps: int = 25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = int(frames.shape[2])
        stream.height = int(frames.shape[1])
        stream.pix_fmt = "yuv420p"
        for img in frames:
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class _DummyAnyPos(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        pose = torch.tensor(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
             0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            dtype=torch.float32,
            device=x.device,
        )
        return pose.unsqueeze(0).expand(b, -1).contiguous()


@pytest.fixture
def video_case(tmp_path: Path):
    eval_root = tmp_path / "eval_data"
    pred_dir = tmp_path / "pred"
    leaf = eval_root / "build_tower/id"

    n_frames = 10
    rng = np.random.default_rng(7)
    gt_frames = rng.integers(30, 220, size=(n_frames, 64, 64, 3), dtype=np.uint8)
    pred_frames = np.clip(gt_frames.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    pred_frames[0] = gt_frames[0]

    _write_mp4(leaf / "videos/observation.images.cam_high/chunk-000/file-000.mp4", gt_frames)
    _write_mp4(pred_dir / "build_tower/id/episode_000000/head.mp4", pred_frames[:, :32, :32, :])

    state20 = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0,
               0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0]
    (leaf / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({
            "episode_index": pa.array([0] * n_frames, type=pa.int64()),
            "frame_index": pa.array(list(range(n_frames)), type=pa.int64()),
            "observation.state": pa.array([state20] * n_frames, type=pa.list_(pa.float32(), 20)),
        }),
        leaf / "data/chunk-000/file-000.parquet",
    )

    (leaf / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({
            "episode_index": pa.array([0], type=pa.int64()),
            "length": pa.array([n_frames], type=pa.int64()),
            "data/chunk_index": pa.array([0], type=pa.int64()),
            "data/file_index": pa.array([0], type=pa.int64()),
            "videos/observation.images.cam_high/chunk_index": pa.array([0], type=pa.int64()),
            "videos/observation.images.cam_high/file_index": pa.array([0], type=pa.int64()),
            "videos/observation.images.cam_high/from_timestamp": pa.array([0.0], type=pa.float64()),
            "videos/observation.images.cam_high/to_timestamp": pa.array([n_frames / 25.0], type=pa.float64()),
        }),
        leaf / "meta/episodes/chunk-000/file-000.parquet",
    )
    (leaf / "meta/info.json").write_text(
        json.dumps({
            "fps": 25,
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        }),
        encoding="utf-8",
    )
    (eval_root / "EVALUATION_INDEX.json").write_text(
        json.dumps({"episodes": 1, "groups": [{"path": "build_tower/id", "task": "build_tower", "family": "ID"}]}),
        encoding="utf-8",
    )

    return eval_root, pred_dir


def test_evaluate_cli_video_and_anypos_pipeline(tmp_path: Path, video_case):
    eval_root, pred_dir = video_case
    fake_ckpt = tmp_path / "anypos_final.pt"
    fake_ckpt.write_bytes(b"dummy-anypos")
    fake_repo = tmp_path / "anypos_repo"
    (fake_repo / "idm").mkdir(parents=True, exist_ok=True)
    (fake_repo / "idm/idm.py").write_text("", encoding="utf-8")

    out_dir = tmp_path / "out"
    with patch.object(evaluate_cli, "load_anypos", return_value=(_DummyAnyPos(), {"load": "PASS"})):
        summary = evaluate_cli.evaluate(
            pred_dir=pred_dir,
            eval_data_root=eval_root,
            output=out_dir,
            stride=4,
            anypos_ckpt=fake_ckpt,
            anypos_repo=fake_repo,
            allow_unregistered_anypos=True,
            device_name="cpu",
        )

    assert (out_dir / "metrics_summary.json").is_file()
    assert summary["episodes_evaluated"] == 1
    assert np.isfinite(summary["video_quality"]["pooled_all_cameras"]["psnr"])
    assert np.isfinite(summary["video_quality"]["pooled_all_cameras"]["ssim"])
    assert np.isfinite(summary["video_quality"]["pooled_all_cameras"]["mmse"])
    assert summary["action_following"]["independent_SciPy_audit"] == "PASS"
    left = summary["action_following"]["primary_actual_EE"]["arms"]["left"]
    assert left["position"]["all_frame_metrics"]["MAE_mm"] == 0.0
    assert left["rotation"]["all_frame_metrics"]["MAE_deg"] == 0.0


def test_root_launcher_scores_video_and_enforces_requested_coverage(tmp_path: Path, video_case):
    eval_root, pred_dir = video_case
    root = Path(__file__).resolve().parents[3]
    work = tmp_path / "workflow output"
    cmd = [sys.executable, str(root / "scripts/roboquiz.py"), "t2", "eval", "--pred-dir", str(pred_dir),
           "--eval-data", str(eval_root), "--work-dir", str(work), "--skip-anypos"]
    result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "1/600 cases scored" in result.stdout
    report = json.loads((work / "metrics_summary.json").read_text())
    assert report["episodes_evaluated"] == 1 and not report["anypos_enabled"]

    result = subprocess.run([*cmd, "--require-full"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert "partial report retained" in result.stderr
    assert (work / "metrics_summary.json").is_file()
