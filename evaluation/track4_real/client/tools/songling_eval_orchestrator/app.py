#!/usr/bin/env python3
"""Songling one-stop real-robot evaluation web application."""

from __future__ import annotations

import argparse
import io
import json
import os
import secrets
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from flask import Flask, Response, jsonify, render_template, request, send_file
from PIL import Image, ImageDraw
import numpy as np

try:
    from .evaluation_groups import evaluation_groups
except ImportError:
    from evaluation_groups import evaluation_groups

try:
    from .core import (
        DEFAULT_CONFIG_PATH,
        ConfigStore,
        EvalError,
        EvalOrchestrator,
        LayoutCatalog,
        RosBridge,
        TaskCatalog,
    )
    from .model_catalog import catalog_eval_groups
except ImportError:
    from core import (
        DEFAULT_CONFIG_PATH,
        ConfigStore,
        EvalError,
        EvalOrchestrator,
        LayoutCatalog,
        RosBridge,
        TaskCatalog,
    )
    from model_catalog import catalog_eval_groups


def create_app(
    config_path: Path = DEFAULT_CONFIG_PATH,
    start_ros: bool = False,
    *,
    config_defaults: Optional[Dict[str, Any]] = None,
    tasks_path: Optional[Path] = None,
    ros_factory: Callable[[Dict[str, Any]], Any] = RosBridge,
    recorder_factory: Optional[Callable[[Dict[str, Any]], Any]] = None,
    robot_code: str = "songling",
    robot_display: str = "Songling",
    tool_name: str = "songling_eval_orchestrator",
    ros_generation: int = 1,
    layout_port: int = 5052,
) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.update(
        JSON_AS_ASCII=False,
        MAX_CONTENT_LENGTH=2 * 1024 * 1024,
    )
    action_token = secrets.token_urlsafe(24)

    config_store = ConfigStore(Path(config_path), defaults=config_defaults)
    tasks = TaskCatalog(tasks_path) if tasks_path else TaskCatalog()
    config = config_store.get()
    layouts = LayoutCatalog(Path(config["paths"]["layouts"]))
    ros = ros_factory(config)
    if start_ros:
        ros.start()
    orchestrator = EvalOrchestrator(
        config_store,
        tasks,
        layouts,
        ros,
        robot_code=robot_code,
        robot_display=robot_display,
    )
    if recorder_factory is not None:
        orchestrator.dcs = recorder_factory(config)

    app.extensions["eval_config"] = config_store
    app.extensions["eval_tasks"] = tasks
    app.extensions["eval_layouts"] = layouts
    app.extensions["eval_ros"] = ros
    app.extensions["eval_orchestrator"] = orchestrator
    app.extensions["eval_action_token"] = action_token

    @app.before_request
    def require_action_token():
        if (
            request.path.startswith("/api/")
            and request.method in {"POST", "PUT", "PATCH", "DELETE"}
            and request.headers.get("X-Eval-Token") != action_token
        ):
            raise EvalError("操作令牌无效，请刷新本工具页面", 403, "action_token_invalid")

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.path.startswith("/api/") or request.path.startswith("/live/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(EvalError)
    def handle_eval_error(error: EvalError):
        return (
            jsonify({"success": False, "error": str(error), "code": error.code}),
            error.status,
        )

    @app.errorhandler(404)
    def handle_not_found(_error):
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": "API 不存在"}), 404
        return "Not found", 404

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            action_token=action_token,
            config_path=str(config_store.path),
            robot_code=robot_code,
            robot_display=robot_display,
            ros_generation=ros_generation,
            layout_port=layout_port,
            pyrua_only=(robot_code == "songling" and (os.environ.get("ROBOQUIZ_PYRUA_ONLY") if os.environ.get("ROBOQUIZ_PYRUA_ONLY") is not None else os.environ.get("ROBOEXAM_PYRUA_ONLY", "1")) == "1"),
        )

    @app.get("/api/tasks")
    def api_tasks():
        return jsonify(tasks.public())

    @app.get("/api/config")
    def api_get_config():
        return jsonify(
            {
                "config": config_store.get(),
                "path": str(config_store.path),
                "cameraConfigRestartRequired": False,
            }
        )

    @app.put("/api/config")
    def api_save_config():
        if not orchestrator.start_lock.acquire(blocking=False):
            raise EvalError(
                "Rollout 从准备到归档期间不能修改配置",
                409,
                "rollout_config_locked",
            )
        try:
            current = orchestrator.current_status().get("current")
            if current and current.get("status") != "finalized":
                raise EvalError(
                    "Rollout 从准备到归档期间不能修改配置",
                    409,
                    "rollout_config_locked",
                )
            payload = request.get_json(silent=True) or {}
            before = config_store.get()
            update = payload.get("config", payload)
            if not isinstance(update, dict):
                raise EvalError("配置必须是 JSON 对象")
            orchestrator.baselines.validate_update(update)
            saved = config_store.save(update)
            orchestrator.refresh_config()
            return jsonify(
                {
                    "success": True,
                    "config": saved,
                    "path": str(config_store.path),
                    "cameraConfigRestartRequired": (
                        before.get("cameras") != saved.get("cameras")
                        or before.get("robotTopics") != saved.get("robotTopics")
                    ),
                }
            )
        finally:
            orchestrator.start_lock.release()

    @app.get("/api/layouts")
    def api_layouts():
        orchestrator.refresh_config()
        return jsonify(
            {
                "layouts": layouts.records(),
                "evaluationSets": layouts.evaluation_sets(),
                "directory": str(layouts.root),
            }
        )

    @app.get("/api/layouts/<layout_id>/<filename>")
    def api_layout_image(layout_id: str, filename: str):
        path = layouts.image_path(layout_id, filename)
        return send_file(path, conditional=True, max_age=0)

    @app.get("/live/<camera>.jpg")
    def camera_snapshot(camera: str):
        return Response(ros.snapshot(camera), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/live/front_overlay.jpg")
    def front_projection_overlay():
        """Live front view with current towel candidates and projected coordinates."""
        raw = ros.snapshot("front")
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        array = np.asarray(image)
        r, g, b = array[..., 0].astype(np.int16), array[..., 1].astype(np.int16), array[..., 2].astype(np.int16)
        mask = (b > 70) & (b > r + 25) & (b > g + 5)
        import cv2
        components, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        draw = ImageDraw.Draw(image)
        if components > 1:
            component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            selected = labels == component
            ys, xs = np.where(selected)
            xmin, xmax = int(xs.min()), int(xs.max())
            ymin, ymax = int(ys.min()), int(ys.max())
            draw.rectangle((xmin, ymin, xmax, ymax), outline=(255, 255, 0), width=2)
            pixels = {
                "left_bottom": [xmin + .25 * (xmax - xmin), ymax - 8],
                "right_bottom": [xmax - .25 * (xmax - xmin), ymax - 8],
                "left_top": [xmin + .25 * (xmax - xmin), ymin + 8],
                "right_top": [xmax - .25 * (xmax - xmin), ymin + 8],
                "center": [.5 * (xmin + xmax), .5 * (ymin + ymax)],
            }
            demo = {
                "top_left_outer": [xmin + .10 * (xmax - xmin), ymin + 3],
                "top_right_outer": [xmin + .90 * (xmax - xmin), ymin + 3],
                "bottom_left_outer": [xmin + .10 * (xmax - xmin), ymax - 3],
                "bottom_right_outer": [xmin + .90 * (xmax - xmin), ymax - 3],
                "left_side_outer": [xmin + 3, .5 * (ymin + ymax)],
                "right_side_outer": [xmax - 3, .5 * (ymin + ymax)],
            }
            for name, (u, v) in {**pixels, **demo}.items():
                color = (255, 80, 80) if name in pixels else (80, 255, 80)
                radius = 5 if name in pixels else 4
                draw.ellipse((u-radius, v-radius, u+radius, v+radius), outline=color, width=2)
                draw.text((u+6, v-8), name, fill=color)
            draw.text((10, 10), "projection overlay · front camera · table z=0.175 m",
                      fill=(0, 255, 255))
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=88)
        return Response(output.getvalue(), mimetype="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @app.get("/live/<camera>.mjpg")
    def live_camera(camera: str):
        if camera not in {"front", "left", "right", "reset"}:
            raise EvalError("未知相机", 404, "camera_not_found")
        return Response(
            ros.stream(camera),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/infrastructure")
    def api_infrastructure():
        return jsonify(orchestrator.infrastructure_status())

    @app.post("/api/infrastructure/start")
    def api_start_infrastructure():
        payload = request.get_json(silent=True) or {}
        if payload.get("confirm") is not True:
            raise EvalError("启动基础服务需要明确确认", 409, "confirmation_required")
        service = payload.get("service")
        if service == "all":
            service = None
        return jsonify(orchestrator.start_prerequisite(service))

    @app.get("/api/infrastructure/logs")
    def api_infrastructure_logs():
        service = request.args.get("service") or None
        return jsonify(orchestrator.dcs.prerequisite_logs(service))

    @app.post("/api/a800/test")
    def api_test_a800():
        return jsonify(orchestrator.test_a800())

    @app.get("/api/models")
    def api_models():
        return jsonify(orchestrator.baselines.snapshot())

    @app.get("/api/evaluation-groups")
    def api_evaluation_groups():
        return jsonify({"groups": evaluation_groups()})

    @app.get("/api/eval-groups")
    def api_eval_groups():
        """Read-only three-pair evaluation plan for the current Songling run."""
        return jsonify(catalog_eval_groups(orchestrator.baselines.snapshot()))

    @app.post("/api/models/refresh")
    def api_models_refresh():
        return jsonify(orchestrator.baselines.refresh())

    @app.post("/api/models/select")
    def api_models_select():
        payload = request.get_json(silent=True) or {}
        return jsonify(orchestrator.baselines.select(payload.get("modelId"), payload.get("checkpointId"),
                                                    start=payload.get("start", True)))

    @app.post("/api/a800/start")
    def api_start_a800():
        settings = config_store.get()["a800"]
        if settings.get("modelId"):
            return jsonify(orchestrator.baselines.select(settings["modelId"], settings.get("checkpointId")))
        return jsonify(orchestrator.start_a800())

    @app.post("/api/a800/switch")
    def api_switch_a800():
        payload = request.get_json(silent=True) or {}
        return jsonify(
            orchestrator.switch_a800(
                payload.get("checkpoint"),
                confirm=payload.get("confirm") is True,
            )
        )

    @app.post("/api/a800/stop")
    def api_stop_a800():
        return jsonify(orchestrator.stop_a800())

    @app.get("/api/a800/health")
    def api_a800_health():
        return jsonify(
            {
                "health": orchestrator.policy_health(),
                "process": orchestrator.a800.status(),
                "external": orchestrator.external_server,
                "log": orchestrator.a800_log(),
            }
        )

    @app.post("/api/rollouts/start")
    def api_start_rollout():
        payload = request.get_json(silent=True) or {}
        return jsonify(orchestrator.start_rollout(payload)), 201

    @app.post("/api/rollouts/stop")
    def api_stop_rollout():
        payload = request.get_json(silent=True) or {}
        reason = str(payload.get("reason", "operator_stop")).strip()
        return jsonify(orchestrator.stop_rollout(reason, payload.get("sessionId"),
                                                str(payload.get("mode", "direct")),
                                                background=payload.get("background") is True,
                                                task_id=payload.get("taskId")))

    @app.post("/api/rollouts/emergency-stop")
    def api_software_stop():
        return jsonify(orchestrator.emergency_stop(request.get_json(silent=True) or {}))

    @app.post("/api/robot/capture-home")
    def api_capture_home():
        return jsonify(orchestrator.capture_home(request.get_json(silent=True) or {}))

    @app.post("/api/robot/home")
    def api_home_robot():
        return jsonify(orchestrator.home_robot(request.get_json(silent=True) or {}))

    @app.post("/api/rollouts/recover")
    def api_recover_rollout():
        return jsonify(orchestrator.reconcile_recovered_rollout())

    @app.get("/api/rollouts/status")
    def api_rollout_status():
        return jsonify(orchestrator.current_status())

    @app.post("/api/rollouts/event")
    def api_rollout_event():
        payload = request.get_json(silent=True) or {}
        event_type = str(payload.get("type", "")).strip()
        details = payload.get("details", {})
        if not isinstance(details, dict):
            raise EvalError("事件 details 必须是对象")
        encoded_size = len(str(details).encode("utf-8"))
        if encoded_size > 50000:
            raise EvalError("事件内容过大")
        return jsonify(
            {
                "success": True,
                "event": orchestrator.add_event(event_type, details),
            }
        )

    @app.post("/api/rollouts/score")
    def api_rollout_score():
        payload = request.get_json(silent=True) or {}
        return jsonify(
            {"success": True, "score": orchestrator.save_score(payload)}
        )

    @app.post("/api/rollouts/finalize")
    def api_rollout_finalize():
        return jsonify(
            {"success": True, "packageIndex": orchestrator.finalize()}
        )

    @app.post("/api/rollouts/close-dry-run")
    def api_close_dry_run():
        payload = request.get_json(silent=True) or {}
        return jsonify(
            {"success": True, "packageIndex": orchestrator.close_dry_run(payload)}
        )

    @app.post("/api/rollouts/defer-review")
    def api_defer_review():
        return jsonify(orchestrator.defer_review(request.get_json(silent=True) or {}))

    @app.post("/api/recordings/<package_name>/resume-review")
    def api_resume_review(package_name: str):
        return jsonify(orchestrator.resume_review(package_name, request.get_json(silent=True) or {}))

    @app.post("/api/rollouts/close-unstarted")
    def api_close_unstarted():
        payload = request.get_json(silent=True) or {}
        return jsonify(
            {"success": True, "packageIndex": orchestrator.close_unstarted(payload)}
        )

    @app.get("/api/recordings")
    def api_recordings():
        return jsonify(
            {
                "recordings": orchestrator.recordings(limit=None),
                "directory": config_store.get()["paths"]["recordings"],
            }
        )

    @app.post("/api/recordings/upload")
    def api_upload_recordings():
        payload = request.get_json(silent=True) or {}
        return jsonify(
            orchestrator.upload_recordings(
                payload.get("packages"),
                payload.get("remoteDir", ""),
                payload.get("confirm") is True,
            )
        )

    @app.delete("/api/recordings/<package_name>")
    def api_delete_recording(package_name: str):
        payload = request.get_json(silent=True) or {}
        return jsonify(
            orchestrator.delete_recording(
                package_name,
                payload.get("confirm") is True,
            )
        )

    @app.get("/api/recordings/<package_name>/replay")
    def api_replay_recording(package_name: str):
        try:
            limit = int(request.args.get("limit", "20000"))
        except ValueError:
            limit = 20000
        return jsonify(orchestrator.replay_recording(package_name, limit=limit))

    @app.get("/api/recordings/<package_name>/debug/<path:filename>")
    def api_recording_debug_image(package_name: str, filename: str):
        package_dir = orchestrator._recording_package_dir(package_name).resolve()
        path = (package_dir / "debug" / filename).resolve()
        if package_dir not in path.parents or not path.is_file():
            raise EvalError("调试可视化文件不存在", 404, "debug_file_not_found")
        return send_file(path, conditional=True, max_age=0)

    @app.get("/health")
    def health():
        return jsonify(
            {
                "success": True,
                "tool": tool_name,
                "robot": robot_code,
                "ros": ros.status(),
                "current": orchestrator.current_status()["current"],
            }
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address; keep loopback unless the network is trusted and separately authenticated",
    )
    parser.add_argument("--port", type=int, default=5054)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--no-ros",
        action="store_true",
        help="Do not subscribe to ROS (development/testing only)",
    )
    args = parser.parse_args()
    app = create_app(args.config, start_ros=not args.no_ros)
    orchestrator: EvalOrchestrator = app.extensions["eval_orchestrator"]
    print("=" * 72)
    print("Songling Evaluation Orchestrator")
    print(f"Web: http://{args.host}:{args.port}")
    print(f"Config: {args.config}")
    print("This process never stops external ROS/DCS processes on exit.")
    print("=" * 72)
    try:
        app.run(
            host=args.host,
            port=args.port,
            threaded=True,
            debug=False,
            use_reloader=False,
        )
    finally:
        current = orchestrator.current_status().get("current")
        if current and current.get("status") in {"running", "stop_failed"}:
            try:
                orchestrator.stop_rollout("orchestrator_shutdown")
            except Exception as exc:
                print(f"Warning: failed to stop active rollout cleanly: {exc}")
        if orchestrator.a800.status()["running"] and not orchestrator.external_server:
            orchestrator.a800.stop()
        orchestrator.stop_idle_rgb_screen()
        orchestrator._stop_t1_rgb_player()


if __name__ == "__main__":
    main()
