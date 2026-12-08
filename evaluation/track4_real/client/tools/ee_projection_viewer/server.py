#!/usr/bin/env python3
"""Browse CollectionData and serve cached EE projection visualizations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from flask import Flask, abort, jsonify, request, send_from_directory


ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"
GENERATOR = ROOT / "generate_assets.py"
COLLECTION_ROOT = Path(
    os.environ.get("EE_VIEWER_COLLECTION_ROOT", "/home/agilex/CollectionData")
).resolve()
ID2_ROOT = Path(
    os.environ.get(
        "EE_VIEWER_ID2_ROOT",
        "/home/agilex/.local/share/Trash/files/"
        "agilex_cobotmagic2_dualArm-gripper-3cameras_35_T2_ID2",
    )
).resolve()
CACHE_ROOT = Path(os.environ.get("EE_VIEWER_CACHE_ROOT", str(ROOT / "cache"))).resolve()
DEFAULT_RELATIVE_BAG = (
    "20261010/agilex_cobotmagic2_dualArm-gripper-3cameras_35_T2_ID2/"
    "1010_112645/2026-10-10-11-26-45.mcap"
)
REQUIRED_ASSETS = (
    "manifest.json",
    "telemetry.json",
    "front_raw.mp4",
    "front_projection.mp4",
    "left_raw.mp4",
    "right_raw.mp4",
)

app = Flask(__name__, static_folder=None)
jobs: dict[str, dict[str, Any]] = {}
jobs_lock = threading.Lock()
generator_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ee-generator")


def stable_dataset_id(relative_bag: Path) -> str:
    digest = hashlib.sha256(relative_bag.as_posix().encode("utf-8")).hexdigest()
    return digest[:16]


def cache_directory(dataset_id: str) -> Path:
    return CACHE_ROOT / dataset_id


def calibration_for(directory: Path) -> Optional[Path]:
    optimized = directory / "calibration_bundle_optimized.json"
    if optimized.is_file():
        return optimized
    original = directory / "calibration_bundle.json"
    if original.is_file():
        return original
    candidates = sorted(directory.glob("calibration_bundle*.json"))
    return candidates[0] if candidates else None


def cache_is_ready(dataset_id: str) -> bool:
    directory = cache_directory(dataset_id)
    if not all((directory / name).is_file() for name in REQUIRED_ASSETS):
        return False
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return int(manifest.get("generatorVersion", 0)) >= 2


def discover_datasets() -> list[dict[str, Any]]:
    datasets: list[dict[str, Any]] = []
    sources = [(COLLECTION_ROOT, None)]
    if ID2_ROOT.is_dir():
        sources.append((ID2_ROOT, "ID2_TRASH"))
    for source_root, virtual_prefix in sources:
        if not source_root.is_dir():
            continue
        for bag in source_root.rglob("*.mcap"):
            if not bag.is_file():
                continue
            try:
                source_relative = bag.relative_to(source_root)
            except ValueError:
                continue
            if virtual_prefix:
                relative_bag = Path(virtual_prefix) / source_root.name / source_relative
                group = source_root.name
            else:
                relative_bag = source_relative
                parts = source_relative.parts
                group = parts[-3] if len(parts) >= 3 else source_root.name
            calibration = calibration_for(bag.parent)
            dataset_id = stable_dataset_id(relative_bag)
            stat = bag.stat()
            datasets.append(
                {
                    "id": dataset_id,
                    "relativePath": relative_bag.as_posix(),
                    "relativeDirectory": relative_bag.parent.as_posix(),
                    "directory": str(bag.parent),
                    "sourceRoot": str(source_root),
                    "bag": bag.name,
                    "bytes": stat.st_size,
                    "modifiedNs": stat.st_mtime_ns,
                    "calibration": calibration.name if calibration else None,
                    "supported": calibration is not None,
                    "ready": cache_is_ready(dataset_id),
                    "group": group,
                    "name": bag.parent.name,
                }
            )
    datasets.sort(key=lambda item: item["relativePath"], reverse=True)
    return datasets


def dataset_map() -> dict[str, dict[str, Any]]:
    return {dataset["id"]: dataset for dataset in discover_datasets()}


def public_job_status(dataset_id: str, ready: Optional[bool] = None) -> dict[str, Any]:
    if ready is None:
        ready = cache_is_ready(dataset_id)
    with jobs_lock:
        job = dict(jobs.get(dataset_id, {}))
    if not job:
        state = "ready" if ready else "not_generated"
        return {
            "datasetId": dataset_id,
            "state": state,
            "progress": 100 if ready else 0,
            "message": "缓存可直接使用" if ready else "尚未生成可视化缓存",
            "assetBase": f"/dataset-assets/{dataset_id}/" if ready else None,
        }
    if ready and job.get("state") == "completed":
        job["state"] = "ready"
    job["datasetId"] = dataset_id
    job["assetBase"] = (
        f"/dataset-assets/{dataset_id}/" if job.get("state") in ("ready", "completed") else None
    )
    return job


def update_job(dataset_id: str, **values: Any) -> None:
    with jobs_lock:
        jobs.setdefault(dataset_id, {}).update(values)


def generation_worker(dataset: dict[str, Any]) -> None:
    dataset_id = dataset["id"]
    output = cache_directory(dataset_id)
    output.mkdir(parents=True, exist_ok=True)
    update_job(
        dataset_id,
        state="running",
        progress=1,
        message="启动离线重算",
        logs=[],
    )
    command = [
        sys.executable,
        "-u",
        str(GENERATOR),
        "--dataset",
        dataset["directory"],
        "--output",
        str(output),
    ]
    step_progress = {1: 4, 2: 18, 3: 30, 4: 72, 5: 94, 6: 100}
    try:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            match = re.match(r"\[(\d+)/6\]\s*(.*)", line)
            with jobs_lock:
                job = jobs[dataset_id]
                logs = list(job.get("logs", []))
                logs.append(line)
                job["logs"] = logs[-12:]
                if match:
                    step = int(match.group(1))
                    job["progress"] = step_progress.get(step, job.get("progress", 1))
                    job["message"] = match.group(2)
                elif "投影视频" in line:
                    frame_match = re.search(r"(\d+)/(\d+)", line)
                    if frame_match:
                        current, total = map(int, frame_match.groups())
                        job["progress"] = 72 + round(20 * current / max(total, 1))
                        job["message"] = line
        return_code = process.wait()
        if return_code:
            update_job(
                dataset_id,
                state="error",
                message=f"生成器退出码 {return_code}",
                progress=0,
            )
        elif not cache_is_ready(dataset_id):
            update_job(
                dataset_id,
                state="error",
                message="生成结束但缓存文件不完整",
                progress=0,
            )
        else:
            update_job(
                dataset_id,
                state="completed",
                message="可视化缓存生成完成",
                progress=100,
            )
    except Exception as error:
        update_job(
            dataset_id,
            state="error",
            message=f"{type(error).__name__}: {error}",
            progress=0,
        )


@app.get("/")
def index():
    return send_from_directory(WEB_ROOT, "index.html", conditional=True)


@app.get("/assets/<path:filename>")
def assets(filename: str):
    return send_from_directory(WEB_ROOT, filename, conditional=True)


@app.get("/dataset-assets/<dataset_id>/<path:filename>")
def dataset_assets(dataset_id: str, filename: str):
    if not re.fullmatch(r"[0-9a-f]{16}", dataset_id):
        abort(404)
    return send_from_directory(cache_directory(dataset_id), filename, conditional=True)


@app.get("/api/datasets")
def list_datasets():
    datasets = discover_datasets()
    default_id = None
    preferred_id2 = next(
        (
            dataset
            for dataset in datasets
            if "ID2" in dataset["group"] and dataset["name"] == "1010_112645"
        ),
        None,
    ) or next(
        (
            dataset
            for dataset in datasets
            if "ID2" in dataset["group"] and dataset["ready"]
        ),
        None,
    ) or next(
        (dataset for dataset in datasets if "ID2" in dataset["group"]),
        None,
    )
    if preferred_id2:
        default_id = preferred_id2["id"]
    for dataset in datasets:
        if default_id is None and dataset["relativePath"] == DEFAULT_RELATIVE_BAG:
            default_id = dataset["id"]
            break
    if default_id is None and request.args.get("preferReady", "1") != "0":
        ready = next((dataset for dataset in datasets if dataset["ready"]), None)
        if ready:
            default_id = ready["id"]
    return jsonify(
        {
            "collectionRoot": str(COLLECTION_ROOT),
            "id2Root": str(ID2_ROOT),
            "cacheRoot": str(CACHE_ROOT),
            "count": len(datasets),
            "defaultId": default_id or (datasets[0]["id"] if datasets else None),
            "datasets": datasets,
        }
    )


@app.get("/api/datasets/<dataset_id>/status")
def dataset_status(dataset_id: str):
    dataset = dataset_map().get(dataset_id)
    with jobs_lock:
        known_job = dataset_id in jobs
    if dataset is None and not known_job and not cache_is_ready(dataset_id):
        abort(404)
    return jsonify(
        public_job_status(
            dataset_id,
            ready=dataset["ready"] if dataset is not None else cache_is_ready(dataset_id),
        )
    )


@app.post("/api/datasets/<dataset_id>/generate")
def generate_dataset(dataset_id: str):
    dataset = dataset_map().get(dataset_id)
    if dataset is None:
        abort(404)
    if not dataset["supported"]:
        return jsonify({"error": "该记录缺少 calibration_bundle JSON"}), 400
    if dataset["ready"]:
        return jsonify(public_job_status(dataset_id, ready=True))
    with jobs_lock:
        existing = jobs.get(dataset_id)
        already_running = bool(existing and existing.get("state") in ("queued", "running"))
        if not already_running:
            jobs[dataset_id] = {
                "state": "queued",
                "progress": 0,
                "message": "已进入生成队列",
                "logs": [],
            }
    if not already_running:
        generator_executor.submit(generation_worker, dataset)
    return jsonify(public_job_status(dataset_id, ready=False)), 202


@app.get("/api/health")
def health():
    datasets = discover_datasets()
    return jsonify(
        {
            "ok": COLLECTION_ROOT.is_dir(),
            "collectionRoot": str(COLLECTION_ROOT),
            "id2Root": str(ID2_ROOT),
            "id2Available": ID2_ROOT.is_dir(),
            "datasetCount": len(datasets),
            "readyCount": sum(bool(dataset["ready"]) for dataset in datasets),
        }
    )


@app.after_request
def cache_policy(response):
    if response.mimetype == "application/json":
        response.headers["Cache-Control"] = "no-store"
    elif response.mimetype and response.mimetype.startswith("video/"):
        response.headers["Cache-Control"] = "private, max-age=3600"
    return response


def main() -> None:
    global COLLECTION_ROOT, ID2_ROOT, CACHE_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--collection-root", type=Path, default=COLLECTION_ROOT)
    parser.add_argument("--id2-root", type=Path, default=ID2_ROOT)
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    args = parser.parse_args()
    COLLECTION_ROOT = args.collection_root.resolve()
    ID2_ROOT = args.id2_root.resolve()
    CACHE_ROOT = args.cache_root.resolve()
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    print(f"CollectionData: {COLLECTION_ROOT}")
    print(f"ID2 数据源: {ID2_ROOT}")
    print(f"可视化缓存: {CACHE_ROOT}")
    print(f"EE 投影校验台: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
