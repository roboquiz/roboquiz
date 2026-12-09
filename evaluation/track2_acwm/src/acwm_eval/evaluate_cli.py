"""Unified Track 2 ACWM offline evaluation CLI (pixel metrics + AnyPos 18D action following)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from . import action_following_v2, openloop_ab
from .anypos_frozen_loader_v1 import load_anypos

KNOWN_ANYPOS_SHA256 = {
    "anypos_clean2400_v5": "1632a7bc566ffedc1c8c5615aa51c814c2a89d8933068bcb8daa5cb7dd5af9f9",
    "anypos_robodojo_v4": "c1c1e01a420c7dde7254ec9612d96f0deeb70c6e6bc1f35c99e8cf2f58c9e5e7",
}
EE18_COLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18]
CAM_TO_LEROBOT = {
    "head": "observation.images.cam_high",
    "left_wrist": "observation.images.cam_left_wrist",
    "right_wrist": "observation.images.cam_right_wrist",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _resolve_eval_root(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    for key in ("ROBOQUIZ_EVAL_DATA_ROOT", "ROBOEXAM_EVAL_DATA_ROOT"):
        val = os.environ.get(key)
        if val:
            return Path(val).expanduser().resolve()
    base = os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT")
    if base:
        return (Path(base).expanduser() / "data/eval").resolve()
    cand = _resolve_repo_root() / "data/roboquiz/data/eval"
    if cand.is_dir():
        return cand.resolve()
    raise SystemExit("Pass --eval-data-root or set ROBOQUIZ_EVAL_DATA_ROOT")


def _resolve_anypos_ckpt(explicit: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit.expanduser())
    if os.environ.get("ROBOQUIZ_ANYPOS_CKPT"):
        candidates.append(Path(os.environ["ROBOQUIZ_ANYPOS_CKPT"]).expanduser())
    for env_key in ("ROBOQUIZ_DATA_ROOT", "ROBOEXAM_DATA_ROOT"):
        base = os.environ.get(env_key)
        if base:
            candidates.append(Path(base).expanduser() / "ckpt/track2_acwm/anypos_clean2400_v5/final.pt")
            candidates.append(Path(base).expanduser() / "ckpt/track2_acwm/anypos_robodojo_v4/final.pt")
    repo_root = _resolve_repo_root()
    candidates.append(repo_root / "data/roboquiz/ckpt/track2_acwm/anypos_clean2400_v5/final.pt")
    candidates.append(repo_root / "data/roboquiz/ckpt/track2_acwm/anypos_robodojo_v4/final.pt")
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "AnyPos checkpoint not found. Download with `python3 scripts/download_data.py --components ckpt_track2` "
        "or pass --anypos-ckpt / set ROBOQUIZ_ANYPOS_CKPT (or pass --skip-anypos)."
    )


def _resolve_anypos_repo(explicit: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit.expanduser())
    if os.environ.get("ROBOQUIZ_ANYPOS_REPO"):
        candidates.append(Path(os.environ["ROBOQUIZ_ANYPOS_REPO"]).expanduser())
    repo_root = _resolve_repo_root()
    candidates.extend([
        repo_root / "baselines/third_party_clones/anypos_reader",
        repo_root / "baselines/acwm/anypos_reader/AnyPos",
    ])
    for cand in candidates:
        if (cand / "idm/idm.py").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "AnyPos upstream code not found. Run `bash baselines/setup_baseline.sh anypos_reader` "
        "or pass --anypos-repo / set ROBOQUIZ_ANYPOS_REPO."
    )


def _decode_video_frames(path: Path, start_frame: int = 0, max_frames: int | None = None, fps: float = 25.0) -> np.ndarray:
    frames: list[np.ndarray] = []
    expected_end = None if max_frames is None else start_frame + max_frames
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if start_frame > 0:
            container.seek(int((start_frame / fps) / float(stream.time_base)), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is not None and stream.time_base is not None:
                idx = round(float(frame.pts * stream.time_base) * fps)
            else:
                idx = start_frame + len(frames)
            if idx < start_frame:
                continue
            if expected_end is not None and idx >= expected_end:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
            if max_frames is not None and len(frames) >= max_frames:
                break
    if not frames:
        raise ValueError(f"Decoded 0 frames from {path} (start_frame={start_frame}, max_frames={max_frames})")
    return np.stack(frames, axis=0).astype(np.uint8, copy=False)


def _resize_video_uint8(frames: np.ndarray, height: int, width: int) -> np.ndarray:
    if frames.shape[1] == height and frames.shape[2] == width:
        return frames
    tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    resized = F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False, antialias=True)
    return (resized.clamp(0.0, 1.0) * 255.0).round().byte().permute(0, 2, 3, 1).numpy()


def _predict_anypos_poses(net: Any, frames_uint8: np.ndarray, device: torch.device, batch_size: int = 8) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    outputs: list[np.ndarray] = []
    net.eval()
    with torch.inference_mode():
        for start in range(0, len(frames_uint8), batch_size):
            chunk = frames_uint8[start : start + batch_size]
            x = torch.from_numpy(chunk.copy()).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            x = F.interpolate(x, size=(518, 518), mode="bilinear", align_corners=False, antialias=True)
            x = (x - mean) / std
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = net(x)
            else:
                pred = net(x)
            outputs.append(pred.float().cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32)


def _find_episode_metadata(leaf: Path) -> dict[int, dict[str, Any]]:
    by_ep: dict[int, dict[str, Any]] = {}
    for pq_path in sorted((leaf / "meta/episodes").rglob("*.parquet")):
        for row in pq.read_table(pq_path).to_pylist():
            by_ep[int(row["episode_index"])] = row
    return by_ep


def _discover_group_predictions(pred_group_dir: Path) -> list[tuple[int, dict[str, Path]]]:
    discovered: list[tuple[int, dict[str, Path]]] = []
    if not pred_group_dir.is_dir():
        return discovered
    for ep_dir in sorted(p for p in pred_group_dir.iterdir() if p.is_dir() and p.name.startswith("episode_")):
        try:
            ep_idx = int(ep_dir.name.split("_")[-1])
        except ValueError:
            continue
        cams = {cam: ep_dir / f"{cam}.mp4" for cam in CAM_TO_LEROBOT if (ep_dir / f"{cam}.mp4").is_file()}
        if cams:
            discovered.append((ep_idx, cams))
    if not discovered:
        for mp4 in sorted(pred_group_dir.glob("episode_*.mp4")):
            try:
                ep_idx = int(mp4.stem.split("_")[-1])
            except ValueError:
                continue
            discovered.append((ep_idx, {"head": mp4}))
    return discovered


def _load_actual_ee18(leaf: Path, info: dict[str, Any], ep_row: dict[str, Any], indices: np.ndarray) -> np.ndarray:
    ep_idx = int(ep_row["episode_index"])
    pq_path = leaf / info["data_path"].format(
        chunk_index=ep_row["data/chunk_index"],
        file_index=ep_row["data/file_index"],
    )
    table = pq.read_table(pq_path)
    table = table.filter(pc.equal(table["episode_index"], ep_idx))
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    return states[indices][:, EE18_COLS]


def evaluate(
    pred_dir: Path,
    eval_data_root: Path | None = None,
    output: Path | None = None,
    stride: int = 4,
    eta: float = 0.01,
    anypos_ckpt: Path | None = None,
    anypos_repo: Path | None = None,
    skip_anypos: bool = False,
    allow_unregistered_anypos: bool = False,
    device_name: str = "auto",
) -> dict[str, Any]:
    pred_dir = Path(pred_dir).expanduser().resolve()
    eval_root = _resolve_eval_root(eval_data_root)
    if stride < 1:
        raise ValueError("--stride must be >= 1")

    index = json.loads((eval_root / "EVALUATION_INDEX.json").read_text(encoding="utf-8"))

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    anypos_net = None
    anypos_audit = None
    if not skip_anypos:
        ckpt_path = _resolve_anypos_ckpt(anypos_ckpt)
        repo_path = _resolve_anypos_repo(anypos_repo)
        ckpt_sha = sha256_file(ckpt_path)
        if not allow_unregistered_anypos and ckpt_sha not in KNOWN_ANYPOS_SHA256.values():
            raise ValueError(
                f"Unrecognized AnyPos checkpoint SHA256 {ckpt_sha} for {ckpt_path}; "
                "expected frozen v5/v4 weights or pass --allow-unregistered-anypos."
            )
        anypos_net, anypos_audit = load_anypos({
            "anypos_upstream": str(repo_path),
            "anypos_checkpoint": str(ckpt_path),
            "anypos_sha256": ckpt_sha,
        })
        anypos_net = anypos_net.to(device).eval()

    episode_reports: list[dict[str, Any]] = []
    cam_psnrs: dict[str, list[float]] = {c: [] for c in CAM_TO_LEROBOT}
    cam_ssims: dict[str, list[float]] = {c: [] for c in CAM_TO_LEROBOT}
    cam_mmse_num: dict[str, float] = {c: 0.0 for c in CAM_TO_LEROBOT}
    cam_mmse_den: dict[str, float] = {c: 0.0 for c in CAM_TO_LEROBOT}
    cam_pred_motion_l1: dict[str, list[float]] = {c: [] for c in CAM_TO_LEROBOT}
    cam_gt_motion_l1: dict[str, list[float]] = {c: [] for c in CAM_TO_LEROBOT}

    pooled_primary_arrays: list[dict[str, np.ndarray]] = []
    pooled_rel_arrays: list[dict[str, np.ndarray]] = []
    pooled_gt_diag_arrays: list[dict[str, np.ndarray]] = []

    for grp in index["groups"]:
        rel_group = grp["path"]
        pred_group_dir = pred_dir / rel_group
        preds = _discover_group_predictions(pred_group_dir)
        if not preds:
            continue

        leaf = eval_root / rel_group
        info = json.loads((leaf / "meta/info.json").read_text(encoding="utf-8"))
        fps = float(info["fps"])
        ep_rows = _find_episode_metadata(leaf)

        for ep_idx, cam_paths in preds:
            if ep_idx not in ep_rows:
                raise KeyError(f"Episode {ep_idx} missing in {leaf / 'meta/episodes'}")
            ep_row = ep_rows[ep_idx]
            n_gt = int(ep_row["length"])
            ep_key = f"{rel_group}/episode_{ep_idx:06d}"

            cam_results: dict[str, Any] = {}
            gt_head_grid = None
            pred_head_grid = None
            eval_grid_indices = None

            for cam, pred_video in cam_paths.items():
                lerobot_key = CAM_TO_LEROBOT[cam]
                pred_raw = _decode_video_frames(pred_video, start_frame=0, fps=fps)
                n_cmp = min(len(pred_raw), n_gt)
                idx = np.arange(0, n_cmp, stride, dtype=int)
                if len(idx) < 2:
                    raise ValueError(f"{ep_key}/{cam}: need at least 2 grid frames after stride={stride}")

                prefix = f"videos/{lerobot_key}/"
                gt_video = leaf / info["video_path"].format(
                    video_key=lerobot_key,
                    chunk_index=ep_row[prefix + "chunk_index"],
                    file_index=ep_row[prefix + "file_index"],
                )
                gt_start = round(float(ep_row[prefix + "from_timestamp"]) * fps)
                gt_raw = _decode_video_frames(gt_video, start_frame=gt_start, max_frames=n_cmp, fps=fps)

                pred_grid = pred_raw[idx]
                gt_grid = _resize_video_uint8(gt_raw[idx], pred_grid.shape[1], pred_grid.shape[2])

                px = openloop_ab.pixel_metrics(gt_grid, pred_grid, eta=eta)
                pred_l1 = float(np.abs(pred_grid[2:].astype(np.float64) - pred_grid[1:-1].astype(np.float64)).mean()) if len(idx) >= 3 else 0.0
                gt_l1 = float(np.abs(gt_grid[2:].astype(np.float64) - gt_grid[1:-1].astype(np.float64)).mean()) if len(idx) >= 3 else 0.0

                cam_results[cam] = {
                    "frames_compared": int(n_cmp),
                    "grid_frames": int(len(idx)),
                    "gt_native_hw": [int(gt_raw.shape[1]), int(gt_raw.shape[2])],
                    "evaluated_hw": [int(pred_grid.shape[1]), int(pred_grid.shape[2])],
                    "psnr": px["psnr"],
                    "ssim": px["ssim"],
                    "mmse": px["mmse"],
                    "mmse_status": px["mmse_status"],
                    "temporal_delta_l1_pred": pred_l1,
                    "temporal_delta_l1_gt": gt_l1,
                }
                cam_psnrs[cam].append(px["psnr"])
                cam_ssims[cam].append(px["ssim"])
                cam_mmse_num[cam] += px["mmse_numerator"]
                cam_mmse_den[cam] += px["mmse_denominator"]
                cam_pred_motion_l1[cam].append(pred_l1)
                cam_gt_motion_l1[cam].append(gt_l1)

                if cam == "head":
                    gt_head_grid = gt_grid
                    pred_head_grid = pred_grid
                    eval_grid_indices = idx

            ep_entry: dict[str, Any] = {
                "episode_key": ep_key,
                "task": grp["task"],
                "family": grp["family"],
                "episode_index": ep_idx,
                "cameras": cam_results,
            }

            if anypos_net is not None and gt_head_grid is not None and pred_head_grid is not None and eval_grid_indices is not None:
                actual_ee = _load_actual_ee18(leaf, info, ep_row, eval_grid_indices)
                pred_ee = _predict_anypos_poses(anypos_net, pred_head_grid, device)
                gt_reader_ee = _predict_anypos_poses(anypos_net, gt_head_grid, device)
                times = eval_grid_indices.astype(np.float64) / fps

                p_stats, p_arrays = action_following_v2.compare(actual_ee, pred_ee, times, times, future_only=True)
                audit_p = action_following_v2.independent_audit(actual_ee, pred_ee, p_arrays)

                r_stats, r_arrays = action_following_v2.compare(gt_reader_ee, pred_ee, times, times, future_only=True)
                audit_r = action_following_v2.independent_audit(gt_reader_ee, pred_ee, r_arrays)

                g_stats, g_arrays = action_following_v2.compare(actual_ee, gt_reader_ee, times, times, future_only=True)
                audit_g = action_following_v2.independent_audit(actual_ee, gt_reader_ee, g_arrays)

                if not (audit_p == audit_r == audit_g == "PASS"):
                    raise RuntimeError(f"SciPy independent audit failed on {ep_key}")

                pooled_primary_arrays.append(p_arrays)
                pooled_rel_arrays.append(r_arrays)
                pooled_gt_diag_arrays.append(g_arrays)

                ep_entry["action_following"] = {
                    "primary_actual_EE": p_stats,
                    "auxiliary_reader_to_reader": r_stats,
                    "GT_reader_diagnostics": g_stats,
                    "independent_SciPy_audit": "PASS",
                }

            episode_reports.append(ep_entry)

    if not episode_reports:
        raise ValueError(f"No matching predicted episodes found under {pred_dir} matching groups in {eval_root}")

    per_camera_summary: dict[str, Any] = {}
    all_psnr: list[float] = []
    all_ssim: list[float] = []
    total_mmse_num = 0.0
    total_mmse_den = 0.0
    for cam in CAM_TO_LEROBOT:
        if not cam_psnrs[cam]:
            continue
        mmse = cam_mmse_num[cam] / cam_mmse_den[cam] if cam_mmse_den[cam] > 0 else None
        per_camera_summary[cam] = {
            "episodes": len(cam_psnrs[cam]),
            "psnr": float(np.mean(cam_psnrs[cam])),
            "ssim": float(np.mean(cam_ssims[cam])),
            "mmse": float(mmse) if mmse is not None else None,
            "temporal_delta_l1_pred": float(np.mean(cam_pred_motion_l1[cam])),
            "temporal_delta_l1_gt": float(np.mean(cam_gt_motion_l1[cam])),
        }
        all_psnr.extend(cam_psnrs[cam])
        all_ssim.extend(cam_ssims[cam])
        total_mmse_num += cam_mmse_num[cam]
        total_mmse_den += cam_mmse_den[cam]

    summary: dict[str, Any] = {
        "schema": "roboquiz.track2_acwm.eval_cli.v1",
        "pred_dir": str(pred_dir),
        "eval_data_root": str(eval_root),
        "grid_stride": stride,
        "mmse_eta": eta,
        "episodes_evaluated": len(episode_reports),
        "video_quality": {
            "pooled_all_cameras": {
                "streams": len(all_psnr),
                "psnr": float(np.mean(all_psnr)),
                "ssim": float(np.mean(all_ssim)),
                "mmse": float(total_mmse_num / total_mmse_den) if total_mmse_den > 0 else None,
            },
            "per_camera": per_camera_summary,
        },
        "anypos_enabled": bool(anypos_net is not None),
        "anypos_load_audit": anypos_audit,
        "episodes": episode_reports,
    }

    if pooled_primary_arrays:
        def _pool(arr_list: list[dict[str, np.ndarray]]) -> dict[str, Any]:
            merged = {
                k: np.concatenate([a[k] for a in arr_list], axis=0)
                for k in ("position_mm", "rotation_deg", "position_valid", "rotation_valid")
            }
            return action_following_v2.summarize(**merged)

        summary["action_following"] = {
            "protocol": action_following_v2.PROTOCOL,
            "independent_SciPy_audit": "PASS",
            "primary_actual_EE": _pool(pooled_primary_arrays),
            "auxiliary_reader_to_reader": _pool(pooled_rel_arrays),
            "GT_reader_diagnostics": _pool(pooled_gt_diag_arrays),
        }

    if output is not None:
        out_path = Path(output).expanduser().resolve()
        if out_path.suffix != ".json":
            out_path = out_path / "metrics_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, required=True, help="Directory containing predicted episode MP4s.")
    parser.add_argument("--eval-data-root", type=Path, default=None, help="Evaluation LeRobot v3 root (defaults to ROBOQUIZ_EVAL_DATA_ROOT).")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON file or directory (writes metrics_summary.json).")
    parser.add_argument("--stride", type=int, default=4, help="Sampling stride on 25 Hz videos (default: 4 -> 0.16 s grid).")
    parser.add_argument("--eta", type=float, default=0.01, help="Motion-weighted MSE floor eta (default: 0.01).")
    parser.add_argument("--anypos-ckpt", type=Path, default=None, help="Path to frozen AnyPos final.pt.")
    parser.add_argument("--anypos-repo", type=Path, default=None, help="Path to AnyPos upstream checkout.")
    parser.add_argument("--skip-anypos", action="store_true", help="Compute video quality metrics only.")
    parser.add_argument("--allow-unregistered-anypos", action="store_true", help="Allow AnyPos checkpoints outside frozen v4/v5 SHA-256s.")
    parser.add_argument("--device", default="auto", help="Execution device for AnyPos reader (auto|cuda|cpu).")
    args = parser.parse_args()

    result = evaluate(
        pred_dir=args.pred_dir,
        eval_data_root=args.eval_data_root,
        output=args.output,
        stride=args.stride,
        eta=args.eta,
        anypos_ckpt=args.anypos_ckpt,
        anypos_repo=args.anypos_repo,
        skip_anypos=args.skip_anypos,
        allow_unregistered_anypos=args.allow_unregistered_anypos,
        device_name=args.device,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
