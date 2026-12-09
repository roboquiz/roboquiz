"""Owned native process with an in-memory ID layout mapping and truth capture."""

from __future__ import annotations

import argparse
from importlib import import_module, util
import sys
from pathlib import Path
from ..compat import load
from ..storage import Journal, file_sha, read_json, write_new


def append_native_audit(journal, kind, payload):
    """Keep native phases in metadata without colliding with Journal's event.

    Copy the payload so the original compatibility helper retains its event API.
    This is audit serialization only; no physics or control state is changed.
    """
    metadata = dict(payload)
    if "event" in metadata:
        metadata["native_phase"] = metadata.pop("event")
    return journal.append(kind, **metadata)


class NoAutonomousPolicy:
    def __init__(self, **kwargs):
        pass

    def call(self, func_name, **kwargs):
        if func_name != "reset":
            raise RuntimeError("Native autonomous policy loop is disabled")

    def close(self):
        pass


def native_seed(case) -> int:
    """The reset seed: the eval index for RoboDojo scenes, else our layout ID."""
    seed = case.get("native_seed")
    return case["layout_id"] if seed is None else seed


def install_layout_mapping(seed_class, case, layout_path):
    """Process-local mapping; never write into upstream Assets/Eval_Layout."""
    seed = native_seed(case)

    def init_eval(self, completed_layout_ids=None, abandoned_layout_ids=None):
        self.eval_seed = self.config.get("seed", 0)
        self.seed_info = {seed: {"scene_layout": str(layout_path)}}
        self.seed_list = [seed]
        self.st_idx, self.ed_idx, self.idx, self.type = 0, 1, 0, "eval"
        self._current_batch_seeds = None

    seed_class.init_eval = init_eval


def configure_id24_render_sync(args, case):
    """Set only this ID24 Kit process's startup fence, before AppLauncher."""
    if case.get("source") != "unibench_id24":
        return None
    import shlex
    from .initial_visual_capture import ZERO_DELAY_SETTINGS

    current = getattr(args, "kit_args", None) or ""
    tokens = shlex.split(current)
    additions = []
    for key, expected in ZERO_DELAY_SETTINGS.items():
        value = "true" if expected is True else str(expected)
        prefix = "--" + key
        matching = [token for token in tokens if token == prefix or token.startswith(prefix + "=")]
        if matching and matching != [prefix + "=" + value]:
            raise ValueError("ID24 conflicting render synchronization startup flag: " + key)
        if not matching:
            additions.append(prefix + "=" + value)
    args.kit_args = " ".join([current, *additions]).strip()
    return {"schema": "agentbench.id24.render-sync-launch.v1",
            "scope": "this_id24_simulator_process_only", "settings": ZERO_DELAY_SETTINGS,
            "applied_before_app_launcher": True, "runtime_readback_required": True,
            "additional_physics_steps": 0, "additional_render_calls": 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--native-root", type=Path, required=True)
    p.add_argument("--episode-root", type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--urdf-version", default=None)
    p.add_argument("--goal-backend-config", type=Path, default=None)
    # AppLauncher arguments are registered only in the simulator environment.
    import cv2  # noqa: F401 - preload OpenCV before Isaac's extension paths
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    args.headless, args.enable_cameras = True, True
    sys.path.insert(0, str(args.native_root.resolve(strict=True)))
    case = read_json(args.case)
    directory = Path(case["directory"])
    official = case.get("source") == "robodojo_eval"
    id24 = case.get("source") == "unibench_id24"
    roboquiz = id24 and case["id24_runtime"]["binding"]["family"] == "roboquiz"
    layout_path = Path(case["layout_path"]) if official or id24 else directory / "layout.json"
    if file_sha(layout_path) != case["layout_sha256"]:
        raise ValueError("Layout changed before native process startup")
    if id24:
        from .id24_backend import verify_server_case

        spec = verify_server_case(case, args.native_root)
        source_runtime = spec["source_runtime"]
        if roboquiz:
            # RoboQuiz simulator/: the task adapters read the episode directory, Metrics logs stay private.
            from .id24_roboquiz import configure_process

            write_new(args.episode_root / "private/roboquiz_process.json",
                      configure_process(case, args.episode_root))
        if case["id24_record"].get("ood24") is not None or case["id24_record"].get("rec24") is not None:
            from .ood24_visual import drop_uncollected_annotators

            source_runtime, dropped = drop_uncollected_annotators(source_runtime)
            if dropped:
                write_new(args.episode_root / "private/ood24_runtime_normalization.json",
                          dict(schema="agentbench.ood24.runtime-normalization.v1",
                               case_id=case["id24_record"]["case_id"], dropped_camera_annotators=dropped,
                               reason="recorder-only annotator not collected by the locked ID24 runtime"))
        edits = ((case["id24_record"].get("ood24") or {}).get("condition") or {}).get("config_edits") or []
        if edits:
            # OOD24 camera height/pitch edits recorded for this case, applied to
            # the native camera config before construction so the live camera
            # and the calibration given to the model are the changed ones.
            from .ood24_visual import apply_config_edits

            source_runtime = apply_config_edits(source_runtime, edits)
            write_new(args.episode_root / "private/ood24_config_edits.json",
                      dict(schema="agentbench.ood24.config-edits.v1", case_id=case["id24_record"]["case_id"],
                           edits=edits, camera_after=source_runtime.get("camera", {}).get("cam_head")))
        enable_monitor = bool(source_runtime.get("task_env", {}).get("Articulation"))
    elif official:
        # RoboDojo's own eval scene: its official eval and task configuration
        # apply unchanged; there is no curated manifest or resolved config.
        # Only the per-task simulator device and render interval follow the
        # curated episodes, so every task runs on the same physics setup.
        sim_runtime = case.get("sim_runtime")
        if not isinstance(sim_runtime, dict) or set(sim_runtime) != {
            "device",
            "render_interval",
        }:
            raise ValueError("Eval scene lacks its simulator settings")
        source_runtime = dict(sim=sim_runtime)
        import yaml

        task_yaml = (
            args.native_root / "task/RoboDojo/config" / f"{case['task_name']}.yml"
        )
        enable_monitor = bool((yaml.safe_load(task_yaml.read_text()) or {}).get("Articulation"))
    else:
        manifest = read_json(directory / "episode_manifest.json")
        if file_sha(directory / "episode_manifest.json") != case["manifest_sha256"]:
            raise ValueError("Source manifest changed before initialization")
        source_runtime = read_json(directory / "runtime_resolved_config.json")
        if (
            file_sha(directory / "runtime_resolved_config.json")
            != manifest["artifacts"]["runtime_resolved_config"]["sha256"]
        ):
            raise ValueError("Runtime configuration checksum mismatch")
        enable_monitor = bool(source_runtime.get("task_env", {}).get("Articulation"))
    if enable_monitor:
        from src.eval_client.physx_warning_monitor import get_monitor

        get_monitor().start(enabled=True)
    from env.seed_manager.seed_manager import SeedManager

    install_layout_mapping(SeedManager, case, layout_path)
    if args.urdf_version:
        import isaaclab
        from .experience import prepare_experience

        source = (
            Path(isaaclab.__file__).resolve().parents[3] / "apps/isaaclab.python.kit"
        )
        sim = Path(util.find_spec("isaacsim").origin).resolve().parent
        extension = sim / "exts/isaacsim.asset.importer.urdf/config/extension.toml"
        args.experience = str(
            prepare_experience(
                source,
                extension,
                args.urdf_version,
                args.episode_root / "private/runtime_experience",
            )
        )
    render_sync_launch = configure_id24_render_sync(args, case)
    if render_sync_launch is not None:
        write_new(args.episode_root / "private/initial_render_sync_launch.json", render_sync_launch)
    app = AppLauncher(args).app
    env = session = None
    try:
        from omegaconf import OmegaConf
        from env.global_configs import ENV_CONFIG_PATH, ROOT_DIR, BENCHMARK
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization
        if id24 and not roboquiz:
            import os
            from .id24_transport import install_transport_package_bridge

            transport = install_transport_package_bridge(
                args.native_root, os.environ["AB_EVALUATOR_RUNTIME_ROOT"])
            write_new(args.episode_root / "private/id24_transport_package.json", transport)
        from src.eval_client import eval_env

        registry = import_module(f"task.{BENCHMARK}.task_registry")
        from .task_dependencies import install_task_dependencies

        id24_preinit = None
        if id24:
            from .id24_backend import install_preinit, install_task_registry

            id24_preinit = install_preinit(case, args.episode_root)
            dependency_receipt = install_task_registry(registry, case)
        else:
            dependency_receipt = install_task_dependencies(
                import_module(f"task.{BENCHMARK}.tasks.{case['task_name']}"), case
            )
        write_new(
            args.episode_root / "private/native_task_dependencies.json",
            dependency_receipt,
        )
        evaluation = load_yaml(str(Path(ENV_CONFIG_PATH) / "arx_x5.yml"))
        evaluation.update(
            task_name=case["task_name"],
            num_envs=1,
            device_id=0,
            eval_batch=False,
            policy_name="Pi_05",
            additional_info="AgentBench",
            seed=case.get("eval_seed") or 0,
            physx_monitor_enabled=enable_monitor,
        )
        values = {
            key: load_yaml(
                str(Path(ENV_CONFIG_PATH) / key / (evaluation["config"][key] + ".yml"))
            )
            for key in ("sim", "scene", "camera", "robot")
        }
        # The capture stores exact task/robot/camera values for the curated variant.
        for key in ("sim", "scene", "camera", "robot"):
            values[key] = OmegaConf.to_container(
                OmegaConf.merge(values[key], source_runtime.get(key, {})), resolve=True
            )
        values.update(
            eval_cfg=evaluation,
            deploy_cfg=dict(port=1, policy_name="Pi_05"),
            task_env=source_runtime.get("task_env")
            or load_yaml(
                registry.task_config_path(
                    str(Path(ROOT_DIR) / "task" / BENCHMARK / "config"),
                    case["task_name"],
                )
            ),
        )
        if id24:
            from .id24_backend import configure_task_config

            values["task_env"] = configure_task_config(case, values["task_env"])
        cfg = OmegaConf.create(values)
        cfg.sim.scene.num_envs = 1
        cfg = process_randomization(cfg)
        cfg, _ = process_config(cfg, task_name=case["task_name"])
        cfg.eval_cfg.eval_num = 1
        cfg.camera.default_frequency = cfg.eval_cfg.observation.collect_freq
        cfg.sim.seed = [native_seed(case)]
        for robot in cfg.robot.robots:
            robot.need_planner = False
        original = eval_env.WsModelClient
        from env.reward_manager.func_parser import Func_Parser
        from env.scene_manager.scene_manager import SceneManager
        from env.scene_manager.objects.garment import GarmentObject
        from env.scene_manager.objects.articulation import ArticulationObject
        from .articulation_compat import install_articulation_dof_host_copy
        from .cloth_compat import (
            install_cloth_initialization_sync,
            read_sdk_physics_settings,
        )
        from .reward_view import install_numpy_pose_view
        from .native_compat import install_garment_pose_compatibility

        install_numpy_pose_view(Func_Parser)
        cloth_audit = Journal(args.episode_root / "private/native_cloth_events.ndjson")
        cloth_receipt = install_cloth_initialization_sync(
            SceneManager,
            GarmentObject,
            audit=lambda event: append_native_audit(
                cloth_audit, "native_cloth_initialization", event
            ),
            physics_settings_reader=read_sdk_physics_settings,
        )
        articulation_audit = Journal(
            args.episode_root / "private/native_articulation_events.ndjson"
        )
        articulation_receipt = install_articulation_dof_host_copy(
            ArticulationObject,
            audit=lambda event: append_native_audit(
                articulation_audit, "native_articulation_metadata", event
            ),
        )
        install_garment_pose_compatibility(
            GarmentObject, read_json(layout_path), args.episode_root
        )
        # Native FuncParser uses NumPy/SciPy, whereas this SDK returns CUDA tensors.
        # Limit conversion to its read-only view; leave the actual layout manager intact.
        write_new(
            args.episode_root / "private/native_compatibility.json",
            dict(
                numpy_pose_predicate_boundary=True,
                physics_parameters_or_predicate_algorithms_modified=False,
                layout_manager_sha256=file_sha(
                    args.native_root / "env/scene_manager/layout_manager.py"
                ),
                func_parser_sha256=file_sha(
                    args.native_root / "env/reward_manager/func_parser.py"
                ),
                particle_cloth_initialization=cloth_receipt,
                particle_cloth_reset_sync_may_add_unrendered_step=True,
                articulation_metadata_host_copy=articulation_receipt,
                scene_manager_sha256=file_sha(
                    args.native_root / "env/scene_manager/scene_manager.py"
                ),
                garment_sha256=file_sha(
                    args.native_root / "env/scene_manager/objects/garment.py"
                ),
            ),
        )
        try:
            eval_env.WsModelClient = NoAutonomousPolicy
            from .initialization_trace import ScopedInitializationTrace

            with ScopedInitializationTrace(
                args.episode_root / "private/initialization_create.ndjson",
                args.episode_root / "private/initialization_create.stacks.log",
            ) as trace:
                with trace.stage("env_create"):
                    env = eval_env.create_eval_env(cfg, app)
        finally:
            eval_env.WsModelClient = original
        if id24:
            from .id24_backend import install_environment

            install_environment(env, case, args.episode_root, preinit=id24_preinit)
        write_new(
            args.episode_root / "private/native_resolved_config.json",
            OmegaConf.to_container(cfg, resolve=True),
        )
        from .source_archive import archive_native_sources

        archive_native_sources(
            args.native_root, args.episode_root, list(sys.modules.values())
        )
        base = load("hybrid_rollout.robodojo.robodojo_server.session").RoboDojoSession
        if id24 and case["id24_runtime"]["binding"]["family"] == "new7":
            from .id24_new7_backend import new7_session_class

            base = new7_session_class(base)
        elif id24 and case["id24_runtime"]["binding"]["family"] == "pack_small":
            from .id24_pack_backend import pack_session_class

            base = pack_session_class(base)
        elif id24 and case["id24_runtime"]["binding"]["family"] == "roboquiz":
            from .id24_roboquiz import roboquiz_session_class

            base = roboquiz_session_class(base)
        if id24 and case["id24_record"].get("rec24") is not None:
            # Failure recovery: replay the recorded failure before the model
            # takes over (adds one RPC; every other operation is unchanged).
            from ..id24.rec24 import failure_session_class

            base = failure_session_class(base, case)
        from .capture import session_class

        selected_session = session_class(base)
        if args.goal_backend_config is not None:
            from .goal_observation import goal_session_class

            selected_session = goal_session_class(
                selected_session, read_json(args.goal_backend_config)
            )
        session = selected_session(
            env,
            args.episode_root / "sim",
            case["task_name"],
            case=case,
            episode_root=args.episode_root,
            layout=read_json(layout_path),
        )
        load("hybrid_rollout.robodojo.robodojo_server.rpc").serve(session, args.port)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        # A partially initialized native object can also fail while closing.
        # Preserve the original failure and still close the Kit application.
        primary_failure = sys.exc_info()[0] is not None
        cleanup_errors = []
        for close in (
            (lambda: session._write_summary("server_close")) if session else None,
            env.close if env else None,
            app.close,
        ):
            if close is None:
                continue
            try:
                close()
            except BaseException as error:
                import traceback

                traceback.print_exc()
                cleanup_errors.append(error)
        if cleanup_errors and not primary_failure:
            raise cleanup_errors[0]


if __name__ == "__main__":
    main()
