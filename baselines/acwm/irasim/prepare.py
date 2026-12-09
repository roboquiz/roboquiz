"""Prepare immutable LeRobot v3 exports; normalization always comes from training."""
import argparse
import json
import os
import shutil
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from common import CAMERAS, ROOT, align_actions, sha256, save_json

DEFAULT_SPLIT = ROOT / "configs/clean2400_group90_10"


def _resolve_data_root(data, evaluation):
    if data:
        return Path(data).resolve()
    keys = (
        ("ROBOQUIZ_EVAL_DATA_ROOT", "ROBOEXAM_EVAL_DATA_ROOT")
        if evaluation
        else ("ROBOQUIZ_TRAIN_DATA_ROOT", "ROBOEXAM_TRAIN_DATA_ROOT")
    )
    for key in keys:
        val = os.environ.get(key)
        if val:
            return Path(val).resolve()
    base = os.environ.get("ROBOQUIZ_DATA_ROOT") or os.environ.get("ROBOEXAM_DATA_ROOT")
    if base:
        return (Path(base) / ("data/eval" if evaluation else "data/train")).resolve()
    raise SystemExit("--data is required (or set ROBOQUIZ_TRAIN_DATA_ROOT / ROBOQUIZ_EVAL_DATA_ROOT)")


def _select_training_members(lists, tasks, max_episodes):
    task_set = set(tasks) if tasks else None
    train_rows = [m for m in lists["train"] if task_set is None or m["task"] in task_set]
    val_rows = [m for m in lists["val"] if task_set is None or m["task"] in task_set]
    if max_episodes is not None:
        if max_episodes < 2 and train_rows and val_rows:
            raise ValueError("--max-episodes must be >= 2 for training so both train and val are populated")
        if train_rows and val_rows:
            val_cap = min(len(val_rows), max(1, max_episodes // 4))
            train_cap = min(len(train_rows), max(1, max_episodes - val_cap))
            val_rows = val_rows[:val_cap]
            train_rows = train_rows[:train_cap]
        else:
            train_rows = train_rows[:max_episodes]
            val_rows = val_rows[:max(0, max_episodes - len(train_rows))]
    return {"train": train_rows, "val": val_rows}


def prepare(data, split, stats_path, output, evaluation=False, tasks=None, max_episodes=None):
    data = _resolve_data_root(data, evaluation)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("Use a new preparation directory; manifests are immutable")
    stats = json.loads(Path(stats_path).read_text())
    quantiles = stats["features"]["action"]
    members = {}
    task_set = set(tasks) if tasks else None
    if evaluation:
        index = json.loads((data / "EVALUATION_INDEX.json").read_text())
        leaves = [
            (g["path"], g["task"], g["family"])
            for g in index["groups"]
            if task_set is None or g["task"] in task_set
        ]
        if not leaves:
            raise ValueError(f"No evaluation groups matched tasks={tasks}")
    else:
        split = Path(split)
        lists = {
            s: [json.loads(line) for line in (split / f"{s}_members.jsonl").read_text().splitlines() if line.strip()]
            for s in ["train", "val"]
        }
        train_ids = {m["physical_group"] for m in lists["train"]}
        val_ids = {m["physical_group"] for m in lists["val"]}
        assert not train_ids & val_ids, "Physical episode leakage between train and val"
        assert stats["training_members_sha256"] == sha256(split / "train_members.jsonl")
        filtered = _select_training_members(lists, tasks, max_episodes)
        for s, rows in filtered.items():
            for member in rows:
                ep = int(member["episode_index"])
                assert ep not in members
                members[ep] = dict(member, split=s)
        if not members:
            raise ValueError(f"No training members matched tasks={tasks}")
        leaves = [("", None, None)]

    records = []
    found = set()
    selected_eval_episodes = 0
    for relative, task, family in leaves:
        leaf = data / relative
        info = json.loads((leaf / "meta/info.json").read_text())
        assert info["fps"] == 25
        for f in sorted((leaf / "meta/episodes").rglob("*.parquet")):
            for row in pq.read_table(f).to_pylist():
                ep = int(row["episode_index"])
                if not evaluation and ep not in members:
                    continue
                if evaluation and max_episodes is not None and selected_eval_episodes >= max_episodes:
                    break
                member = members.get(ep, {}) if not evaluation else {}
                path = leaf / info["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
                if member.get("parquet_sha256"):
                    assert sha256(path) == member["parquet_sha256"], path
                table = pq.read_table(path)
                table = table.filter(pa.compute.equal(table["episode_index"], ep))
                n = len(table)
                assert n == row["length"] and n >= 16
                assert np.array_equal(np.asarray(table["frame_index"]), np.arange(n))
                assert np.allclose(np.asarray(table["timestamp"]), np.arange(n) / 25, atol=5e-5)
                if member:
                    assert n == member["frames"]
                actions = np.asarray(table["action"].to_pylist(), np.float32)
                valid = np.asarray(table["action_valid"], bool) & np.asarray(table["action.mask"].to_pylist(), bool).all(1)
                valid &= ~np.asarray(table["source.terminal_padding"], bool)
                diagnostic = np.asarray(table["source.diagnostic_only"], bool)
                if not evaluation:
                    valid &= ~diagnostic
                actions, starts = align_actions(actions, valid, quantiles["q01"], quantiles["q99"])
                assert len(starts), (relative, ep, "No valid 16-frame windows")
                base = "/".join(x for x in [relative, f"episode_{ep:06d}"] if x)
                arrays = output / "arrays" / f"{base}.npz"
                arrays.parent.mkdir(parents=True, exist_ok=True)
                np.savez(arrays, actions=actions, valid_starts=starts)
                for camera, video_key in CAMERAS.items():
                    prefix = f"videos/{video_key}/"
                    video = leaf / info["video_path"].format(
                        video_key=video_key, chunk_index=row[prefix + "chunk_index"], file_index=row[prefix + "file_index"]
                    )
                    assert video.is_file(), video
                    begin, end = row[prefix + "from_timestamp"], row[prefix + "to_timestamp"]
                    assert abs((end - begin) * 25 - n) < 0.01
                    records.append(dict(
                        key=base + "/" + camera, camera=camera, video_key=video_key,
                        video=str(video), video_bytes=video.stat().st_size, video_mtime_ns=video.stat().st_mtime_ns,
                        from_timestamp=begin, frames=n, episode_index=ep,
                        split="evaluation" if evaluation else member["split"], task=task or member["task"],
                        family=family, instruction=row["tasks"], physical_group=member.get("physical_group"),
                        diagnostic_frames=int(diagnostic.sum()), arrays=str(arrays.relative_to(output)),
                        arrays_sha256=sha256(arrays),
                    ))
                found.add(ep)
                if evaluation:
                    selected_eval_episodes += 1
            if evaluation and max_episodes is not None and selected_eval_episodes >= max_episodes:
                break
        if evaluation and max_episodes is not None and selected_eval_episodes >= max_episodes:
            break
    if not evaluation:
        assert found == set(members), "Missing training split members"
    if evaluation and task_set is None and max_episodes is None:
        assert len(records) == int(index["episodes"]) * 3
    if not evaluation:
        for name in ["train_members.jsonl", "val_members.jsonl"]:
            shutil.copy2(split / name, output / name)
    save_json(output / "normalization_stats.json", stats)
    manifest = dict(
        schema="irasim_threeview.v1", cameras=CAMERAS, dataset=str(data),
        normalization_sha256=sha256(stats_path), fps=25, num_frames=16, video_size=[256, 320],
        alignment="action[t] reaches RGB[t+1]; RGB latency already fixed in canonical export",
        mode="three independent camera streams, shared model weights", records=records,
    )
    save_json(output / "manifest.json", manifest)
    print(json.dumps({"camera_streams": len(records), "episodes": len(records) // 3, "output": str(output)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=None, help="Training or evaluation dataset root (defaults to ROBOQUIZ_* env var).")
    p.add_argument("--split", default=str(DEFAULT_SPLIT), help="Split dir with train_members.jsonl & val_members.jsonl.")
    p.add_argument(
        "--stats",
        default=str(DEFAULT_SPLIT / "normalization_stats.json"),
        help="Training normalization_stats.json, never evaluation stats.",
    )
    p.add_argument("--output", required=True)
    p.add_argument("--evaluation", action="store_true")
    p.add_argument("--tasks", nargs="+", default=None, help="Optional task filter for subset runs (e.g. build_tower).")
    p.add_argument("--max-episodes", type=int, default=None, help="Optional cap on total prepared episodes.")
    a = p.parse_args()
    if not a.evaluation and not a.split:
        p.error("--split is required for training")
    prepare(a.data, a.split, a.stats, a.output, a.evaluation, tasks=a.tasks, max_episodes=a.max_episodes)
