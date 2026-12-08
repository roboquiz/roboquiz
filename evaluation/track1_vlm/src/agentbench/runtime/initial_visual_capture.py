"""Private step-zero pixel/asset evidence from the original render products.

Mask pixels establish renderer-instance coverage, not text readability or task
semantics. No observation, render, physics, reward or policy call is made here.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import io
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image

from ..storage import file_sha, read_json, write_bytes_new, write_new
from .capture_raw import _metadata
from .process_capture import _safe


SCHEMA = "agentbench.initial-visual-evidence.v1"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
CHANNELS = ("distance_to_image_plane", "instance_id_segmentation_fast")


def _unavailable(reason):
    return {"status": "unavailable", "reason": reason}


def _array(value):
    if hasattr(value, "numpy"):
        value = value.numpy()
    elif hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    result = np.array(value, copy=True)
    if result.ndim == 4 and result.shape[0] == 1:
        result = result[0]
    if result.ndim == 3 and result.shape[-1] == 1:
        result = result[..., 0]
    return result


def _clock(env):
    sim = getattr(env, "sim", None)
    context = getattr(sim, "sim", sim)
    index, time = getattr(context, "current_time_step_index", None), getattr(
        context, "current_time", None
    )
    return {
        "physics_step_index": int(index) if type(index) is int else None,
        "sim_time_seconds": (
            float(time) if type(time) in (float, int) and np.isfinite(time) else None
        ),
    }


# Same process-local settings required by the source-verified legacy helper.
# The dispatcher rational time is the SDK Replicator wait-for-render fence;
# it is not comparable with the PhysX clock and is never synthesized here.
ZERO_DELAY_SETTINGS = {
    "/app/updateOrder/checkForHydraRenderComplete": 1000,
    "/app/renderer/waitIdle": True,
    "/app/hydraEngine/waitIdle": True,
}


def _true_setting(value):
    return value is True or type(value) is int and value == 1 or (
        isinstance(value, str) and value.strip().lower() in {"1", "true", "yes", "on"}
    )


def _sdk_render_state():
    """Read real SDK state when the frozen owner tree has no render_sync helper.

    Pure readback: never sets a flag, updates Kit, or advances any clock. A
    missing SDK component stays unknown, including when another is readable.
    """
    result = {"dispatcher_time": None, "zero_delay_active": False, "renderer_mode": None,
              "source": "direct_kit_readback", "zero_delay_settings": {}}
    try:
        import carb.settings

        settings = carb.settings.get_settings()
        actual = {key: settings.get(key) for key in ZERO_DELAY_SETTINGS}
        result["zero_delay_settings"] = actual
        result["renderer_mode"] = settings.get("/rtx/rendermode")
        order = actual["/app/updateOrder/checkForHydraRenderComplete"]
        result["zero_delay_active"] = (
            type(order) is not bool and order is not None and int(order) >= 1000
            and all(_true_setting(actual[key]) for key in ZERO_DELAY_SETTINGS if key.endswith("waitIdle"))
        )
    except (ImportError, AttributeError, RuntimeError, ValueError, TypeError):
        pass
    try:
        import omni.graph.core as og

        node = og.get_node_by_path("/Render/PostProcess/SDGPipeline/PostProcessDispatcher")
        if node:
            numerator = node.get_attribute("outputs:referenceTimeNumerator").get()
            denominator = node.get_attribute("outputs:referenceTimeDenominator").get()
            if (type(numerator) in (int, float) and type(denominator) in (int, float)
                and np.isfinite(numerator) and np.isfinite(denominator) and denominator > 0):
                stamp = float(numerator) / float(denominator)
                if np.isfinite(stamp):
                    result["dispatcher_time"] = stamp
                    result["dispatcher_rational_time"] = [numerator, denominator]
    except (ImportError, AttributeError, RuntimeError, ValueError, TypeError, ZeroDivisionError):
        pass
    return result


def _render_state():
    try:
        from env.camera_manager.capture.render_sync import (
            dispatcher_time,
            zero_delay_active,
        )
        import carb

        return {
            "dispatcher_time": dispatcher_time(),
            "zero_delay_active": bool(zero_delay_active()),
            "renderer_mode": carb.settings.get_settings().get("/rtx/rendermode"),
        }
    except (ImportError, AttributeError, RuntimeError):
        return _sdk_render_state()


def _annotator(channel):
    import omni.replicator.core as rep

    # Native CameraView uses the same API, device and array-copy setting.
    return rep.AnnotatorRegistry.get_annotator(
        channel, device="cuda", do_array_copy=False
    )


def pixel_statistics(ids, info, instances):
    """Bind actual renderer IDs to exact native prim subtrees, without projection."""
    mapping = info.get("idToLabels") if isinstance(info, dict) else None
    if not isinstance(mapping, dict):
        return {
            label: _unavailable("renderer_id_to_prim_map_missing")
            for label in instances
        }
    paths = {}
    for identifier, path in mapping.items():
        try:
            number = int(identifier)
        except (TypeError, ValueError):
            continue
        if number < 0 or str(number) != str(identifier):
            continue
        if (
            isinstance(path, str)
            and path.startswith("/")
            and ".." not in path.split("/")
        ):
            paths[number] = path.rstrip("/")
    results = {}
    for label, root in instances.items():
        if not isinstance(root, str) or not root.startswith("/"):
            results[label] = _unavailable("native_instance_prim_path_missing")
            continue
        bound = sorted(
            number
            for number, path in paths.items()
            if path == root or path.startswith(root.rstrip("/") + "/")
        )
        if not bound:
            results[label] = {
                **_unavailable("instance_not_in_renderer_id_map"),
                "prim_path": root,
            }
            continue
        mask = np.isin(ids, bound)
        y, x = np.nonzero(mask)
        count = len(x)
        results[label] = {
            "status": "captured",
            "reason": None,
            "prim_path": root,
            "instance_ids": bound,
            "visible_pixel_count": count,
            "bbox_xyxy": (
                [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]
                if count
                else None
            ),
            "pixel_fraction": count / ids.size,
            "readability": "not_assessed",
            "semantics": "not_assessed",
            "method": "actual_instance_id_pixel_mask",
            "projection_used_as_visibility": False,
        }
    return results


def _dependency(path):
    """Hash a regular file or an explicitly named member of a USDZ package."""
    if not isinstance(path, str) or not path:
        return _unavailable("asset_path_missing")
    if "[" in path and path.endswith("]"):
        package, member = path.split("[", 1)
        member = member[:-1]
        if "[" in member:
            return {
                **_unavailable("nested_package_dependency_unsupported"),
                "path": path,
            }
        try:
            with zipfile.ZipFile(package) as archive, archive.open(member) as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                size = archive.getinfo(member).file_size
            return {
                "status": "captured",
                "path": path,
                "sha256": digest.hexdigest(),
                "bytes": size,
                "package_sha256": file_sha(package),
            }
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            return {**_unavailable("package_dependency_unreadable"), "path": path}
    try:
        original = Path(path)
        resolved = original.resolve(strict=True)
        if not resolved.is_file():
            return {**_unavailable("asset_dependency_not_regular_file"), "path": path}
        return {
            "status": "captured",
            "path": path,
            "resolved_path": str(resolved),
            "sha256": file_sha(resolved),
            "bytes": resolved.stat().st_size,
        }
    except (OSError, ValueError):
        return {**_unavailable("asset_dependency_unreadable"), "path": path}


def _shader_value(value):
    """Explicit USD value types only; never repr an arbitrary private object."""
    from pxr import Gf, Sdf

    if isinstance(value, Sdf.AssetPath):
        return {"asset_path": value.path, "resolved_path": value.resolvedPath}
    vectors = (Gf.Vec2f, Gf.Vec3f, Gf.Vec4f, Gf.Vec2d, Gf.Vec3d, Gf.Vec4d)
    if isinstance(value, vectors):
        return [float(v) for v in value]
    return _safe(value)


def _materials(stage, root):
    if stage is None or not root:
        return {
            **_unavailable("live_usd_stage_or_prim_missing"),
            "bindings": [],
            "dependencies": [],
        }
    from pxr import Usd, UsdShade

    prim = stage.GetPrimAtPath(root)
    if not prim or not prim.IsValid():
        return {
            **_unavailable("live_usd_instance_prim_missing"),
            "bindings": [],
            "dependencies": [],
        }
    bindings, materials, dependencies = [], {}, {}
    for child in Usd.PrimRange(prim):
        material, _ = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()
        if not material:
            continue
        material_path = str(material.GetPath())
        bindings.append(
            {
                "geometry_prim_path": str(child.GetPath()),
                "material_prim_path": material_path,
            }
        )
        if material_path in materials:
            continue
        shaders = []
        for candidate in Usd.PrimRange(material.GetPrim()):
            if not candidate.IsA(UsdShade.Shader):
                continue
            shader = UsdShade.Shader(candidate)
            source_assets, source_subidentifiers = {}, {}
            for source_type in ("mdl", ""):
                source_asset = shader.GetSourceAsset(source_type)
                if source_asset:
                    value = _shader_value(source_asset)
                    source_assets[source_type or "universal"] = value
                    source_subidentifiers[source_type or "universal"] = (
                        shader.GetSourceAssetSubIdentifier(source_type)
                    )
                    path = value.get("resolved_path") or value["asset_path"]
                    dependencies[path] = _dependency(path)
            inputs = {}
            for item in shader.GetInputs():
                try:
                    value = _shader_value(item.Get())
                except (TypeError, ValueError):
                    value = _unavailable("unsupported_shader_input_value")
                inputs[str(item.GetBaseName())] = value
                if isinstance(value, dict) and "asset_path" in value:
                    path = value.get("resolved_path") or value["asset_path"]
                    dependencies[path] = _dependency(path)
            shaders.append(
                {
                    "prim_path": str(candidate.GetPath()),
                    "shader_id": shader.GetIdAttr().Get(),
                    "inputs": inputs,
                    "source_assets": source_assets,
                    "source_asset_subidentifiers": source_subidentifiers,
                }
            )
        materials[material_path] = shaders
    return {
        "status": "captured",
        "bindings": bindings,
        "materials": materials,
        "dependencies": list(dependencies.values()),
        "color_semantics_verified": False,
    }


def asset_evidence(env, root, *, instances=None):
    """Archive actual metadata, package members and live material input bindings."""
    manager = getattr(env, "scene_manager", None)
    if manager is None or not callable(getattr(manager, "get_objects", None)):
        return {}, {}
    objects = {}
    values = (
        instances.values()
        if instances is not None
        else manager.get_objects(env_ids=[0]).values()
    )
    for obj in values:
        config = getattr(obj, "instance_config", {})
        label = config.get("label") if isinstance(config, Mapping) else None
        if not label:
            continue
        if label in objects and objects[label] is not obj:
            raise ValueError("duplicate_native_visual_instance_label")
        objects[label] = obj
    rows, paths = {}, {}
    for label, obj in sorted(objects.items()):
        prim = (
            getattr(obj, "usd_prim_path", None)
            or getattr(obj, "prim_path", None)
            or getattr(obj, "_prim_path", None)
        )
        paths[label] = prim if isinstance(prim, str) else None
        usd = getattr(obj, "usd_path", None)
        usd = str(usd) if isinstance(usd, Path) else usd
        row = {
            "prim_path": paths[label],
            "usd": _dependency(usd),
            "instance_visual_config": _safe(obj.instance_config.get("visual", {})),
            "dependencies": [],
            "semantics_verified": False,
        }
        for field in ("category_name", "instance_name", "model_name", "model_id"):
            row[field] = _safe(getattr(obj, field, None))
        if isinstance(usd, str) and Path(usd).is_file():
            metadata = Path(usd).parent / "metadata.json"
            row["metadata"] = _dependency(str(metadata))
            if row["metadata"]["status"] == "captured":
                archive = (
                    f"private/initial_asset_metadata/{row['metadata']['sha256']}.json"
                )
                target = Path(root) / archive
                if not target.exists():
                    write_bytes_new(target, metadata.read_bytes())
                row["metadata"]["archive_path"] = archive
            if zipfile.is_zipfile(usd):
                with zipfile.ZipFile(usd) as package:
                    row["dependencies"] = [
                        _dependency(usd + "[" + member.filename + "]")
                        for member in package.infolist()
                        if not member.is_dir()
                    ]
        else:
            row["metadata"] = _unavailable("actual_asset_metadata_path_missing")
        try:
            row["live_materials"] = _materials(
                getattr(obj, "stage", getattr(env, "stage", None)), paths[label]
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            row["live_materials"] = _unavailable("live_material_inspection_unavailable")
        rows[label] = row
    return rows, paths


class InitialVisualCapture:
    """Attach private sensors around the original single initial observation."""

    def __init__(self, env, *, annotator_factory=None, render_state=None, assets=None):
        self.env = env
        self.factory = annotator_factory or _annotator
        self.render_state = render_state or _render_state
        self.assets = assets or asset_evidence
        self.attachments, self.raw, self.failures, self.products = {}, {}, {}, {}

    def __enter__(self):
        self.before = _clock(self.env)
        self.render_before = self.render_state()
        manager = getattr(self.env, "capture_manager", None)
        cameras = getattr(manager, "tiled_cameras", ())
        names = getattr(
            getattr(self.env, "camera_manager", None), "camera_names", [[]]
        )[0]
        for index, camera in enumerate(cameras):
            name = names[index] if index < len(names) else None
            name = "cam_head" if name == "cam_high" else name
            if name not in CAMERAS:
                continue
            product = getattr(camera, "_render_product_path", None)
            if not isinstance(product, str) or not product:
                self.failures[name] = "native_render_product_path_missing"
                continue
            self.products[name] = product
            for channel in CHANNELS:
                try:
                    annotator = self.factory(channel)
                    annotator.attach(product)
                    self.attachments[name, channel] = annotator
                except (
                    ImportError,
                    AttributeError,
                    RuntimeError,
                    ValueError,
                    TypeError,
                ):
                    self.raw[name, channel] = _unavailable(
                        "private_annotator_attach_unavailable"
                    )
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None:
                self.after_observation = _clock(self.env)
                self.render_after = self.render_state()
                for key, annotator in self.attachments.items():
                    try:
                        result = annotator.get_data(device="cpu")
                        info = (
                            result.get("info", {}) if isinstance(result, dict) else {}
                        )
                        data = (
                            result.get("data") if isinstance(result, dict) else result
                        )
                        data = _array(data)
                        try:
                            info = _metadata(info)
                            info_status = "captured"
                        except TypeError:
                            info, info_status = None, "unsupported_metadata_type"
                        if (
                            data.ndim != 2
                            or not data.size
                            or data.dtype.kind not in "buif"
                        ):
                            raise ValueError("invalid_private_sensor_shape_or_dtype")
                        self.raw[key] = {
                            "status": "captured",
                            "data": data,
                            "info": info,
                            "info_status": info_status,
                        }
                    except (AttributeError, RuntimeError, ValueError, TypeError):
                        self.raw[key] = _unavailable(
                            "private_annotator_read_unavailable"
                        )
                self.after_read = _clock(self.env)
                self.render_after_read = self.render_state()
        finally:
            for key, annotator in self.attachments.items():
                try:
                    annotator.detach(self.products[key[0]])
                except (AttributeError, RuntimeError, ValueError, TypeError):
                    self.failures[key[0]] = "private_annotator_detach_unavailable"
        return False

    def save(self, root, episode_id, obs, measurements, *, instances=None):
        root = Path(root)
        assets, instances = self.assets(self.env, root, instances=instances)
        synchronized = (
            (
                self.before
                == getattr(self, "after_observation", None)
                == getattr(self, "after_read", None)
                and self.before["physics_step_index"] is not None
                and self.render_before.get("dispatcher_time") is not None
                and self.render_after.get("dispatcher_time") is not None
                and self.render_after.get("dispatcher_time")
                != self.render_before.get("dispatcher_time")
                and self.render_after == self.render_after_read
                and self.render_after.get("zero_delay_active") is True
            )
            if hasattr(self, "render_after")
            else False
        )
        payload, cameras = {}, {}
        for name in CAMERAS:
            image = np.asarray(obs["cam_high" if name == "cam_head" else name])
            png = io.BytesIO()
            Image.fromarray(image).save(png, format="PNG")
            row = {
                "rgb_array_sha256": hashlib.sha256(
                    np.ascontiguousarray(image).tobytes()
                ).hexdigest(),
                "rgb_public_path": f"public/images/{name}.png",
                "rgb_png_sha256": hashlib.sha256(png.getvalue()).hexdigest(),
                "image_shape_hwc": list(image.shape),
                "calibration": measurements["cameras"][name],
                "render_product_path": self.products.get(name),
                "channels": {},
                "synchronization": {
                    "status": "captured" if synchronized else "unavailable",
                    "reason": (
                        None if synchronized else "same_state_current_render_not_proved"
                    ),
                    "physics_before": self.before,
                    "physics_after_observation": getattr(
                        self, "after_observation", None
                    ),
                    "physics_after_read": getattr(self, "after_read", None),
                    "render_before": self.render_before,
                    "render_after": getattr(self, "render_after", None),
                    "render_after_read": getattr(self, "render_after_read", None),
                },
            }
            for channel in CHANNELS:
                value = self.raw.get(
                    (name, channel),
                    _unavailable(
                        self.failures.get(
                            name, "native_camera_or_annotator_unavailable"
                        )
                    ),
                )
                descriptor = {k: v for k, v in value.items() if k != "data"}
                if value["status"] == "captured":
                    data = value["data"]
                    if data.shape != image.shape[:2] or (
                        channel == "instance_id_segmentation_fast"
                        and data.dtype.kind not in "ui"
                    ):
                        descriptor = _unavailable(
                            "private_sensor_rgb_dimensions_or_id_dtype_mismatch"
                        )
                    else:
                        key = name + "_" + channel
                        payload[key] = data
                        descriptor.update(
                            array_key=key,
                            shape=list(data.shape),
                            dtype=str(data.dtype),
                            finite_elements=int(np.isfinite(data).sum()),
                            nonfinite_elements=int(data.size - np.isfinite(data).sum()),
                        )
                row["channels"][channel] = descriptor
            ids = row["channels"]["instance_id_segmentation_fast"]
            row["objects"] = (
                pixel_statistics(
                    payload[ids["array_key"]], ids.get("info", {}), instances
                )
                if synchronized and ids["status"] == "captured"
                else {
                    label: _unavailable("current_renderer_instance_pixels_unavailable")
                    for label in instances
                }
            )
            cameras[name] = row
        if payload:
            buffer = io.BytesIO()
            np.savez_compressed(buffer, **payload)
            path = "private/initial_visual_evidence.npz"
            digest = write_bytes_new(root / path, buffer.getvalue())
            for camera in cameras.values():
                for descriptor in camera["channels"].values():
                    if descriptor["status"] == "captured":
                        descriptor.update(path=path, sha256=digest)
        observation = f"sim/{episode_id}/observations/000000.npz"
        source = {}
        for name in (
            "env.camera_manager.capture.camera_view",
            "env.camera_manager.capture.render_sync",
        ):
            module = sys.modules.get(name)
            filename = getattr(module, "__file__", None)
            if isinstance(filename, str) and Path(filename).is_file():
                source[name] = {"path": filename, "sha256": file_sha(filename)}
        result = {
            "schema": SCHEMA,
            "episode_id": episode_id,
            "native_step_id": 0,
            "observation": {
                "path": observation,
                "sha256": file_sha(root / observation),
            },
            "implementation_sha256": file_sha(Path(__file__)),
            "native_capture_sources": source,
            "cameras": cameras,
            "assets": assets,
            "instances": instances,
            "scope": "Private renderer pixel and asset evidence only; no readability, OCR, color or shape eligibility inferred.",
            "original_rgb_observation_calls_added": 0,
            "physical_steps_added": 0,
            "reward_calls_added": 0,
            "capabilities": {
                "pixel_masks": (
                    "captured"
                    if synchronized
                    and any(
                        c["channels"]["instance_id_segmentation_fast"]["status"]
                        == "captured"
                        for c in cameras.values()
                    )
                    else "unavailable"
                ),
                "readability": "not_assessed",
                "asset_semantics": "not_assessed",
            },
        }
        write_new(root / "private/initial_visual_evidence.json", result)
        return result


def _bound_file(root, descriptor):
    if not isinstance(descriptor, dict):
        raise ValueError("initial_visual_descriptor_required")
    relative = descriptor.get("path")
    if (
        not isinstance(relative, str)
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
    ):
        raise ValueError("initial_visual_file_binding_changed")
    original = root / relative
    if any(p.is_symlink() for p in (original, *original.parents)):
        raise ValueError("initial_visual_file_binding_changed")
    path = original.resolve(strict=True)
    if (
        not path.is_relative_to(root)
        or path.is_symlink()
        or file_sha(path) != descriptor["sha256"]
    ):
        raise ValueError("initial_visual_file_binding_changed")
    return path


def verify_initial_visual_evidence(root, episode_id=None):
    """Verify private channel evidence without starting any renderer or model.

    The receipt verifies captured bytes, pixel mappings and calibration binding.
    It never upgrades mask evidence into OCR, color or shape qualification.
    """
    root = Path(root).resolve(strict=True)
    path = root / "private/initial_visual_evidence.json"
    evidence = read_json(path)
    if (
        evidence.get("schema") != SCHEMA
        or evidence.get("native_step_id") != 0
        or type(evidence.get("native_step_id")) is not int
        or not isinstance(evidence.get("episode_id"), str)
        or episode_id is not None
        and evidence["episode_id"] != episode_id
        or set(evidence.get("cameras", {})) != set(CAMERAS)
    ):
        raise ValueError("initial_visual_identity_or_camera_scope_changed")
    observation = _bound_file(root, evidence["observation"])
    if evidence["observation"]["path"] != (
        f"sim/{evidence['episode_id']}/observations/000000.npz"
    ):
        raise ValueError("initial_visual_observation_identity_changed")
    initial = read_json(root / "private/runtime_initial_capture.json")
    bound_cameras, channel_count, metadata_count = [], 0, 0
    with np.load(observation, allow_pickle=False) as data:
        for name, camera in evidence["cameras"].items():
            image = data["cam_high" if name == "cam_head" else name]
            if (
                image.dtype != np.uint8
                or list(image.shape) != camera["image_shape_hwc"]
                or image.ndim != 3
                or image.shape[2] != 3
            ):
                raise ValueError("initial_visual_rgb_shape_changed")
            if (
                hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
                != camera["rgb_array_sha256"]
            ):
                raise ValueError("initial_visual_rgb_array_changed")
            png = _bound_file(
                root,
                {"path": camera["rgb_public_path"], "sha256": camera["rgb_png_sha256"]},
            )
            with Image.open(png) as decoded:
                if not np.array_equal(np.asarray(decoded), image):
                    raise ValueError("initial_visual_rgb_pixels_changed")
            actual_calibration = initial["public"]["measurements"]["cameras"][name]
            # The exporter adds the PNG digest after calibration is measured.
            # Bind that value separately; all physical camera fields must match.
            if {
                k: v for k, v in actual_calibration.items() if k != "image_sha256"
            } != camera["calibration"] or actual_calibration.get(
                "image_sha256", camera["rgb_png_sha256"]
            ) != camera[
                "rgb_png_sha256"
            ]:
                raise ValueError("initial_visual_calibration_binding_changed")
            arrays = {}
            if set(camera["channels"]) != set(CHANNELS):
                raise ValueError("initial_visual_channel_contract_changed")
            for channel, descriptor in camera["channels"].items():
                if channel not in CHANNELS or descriptor.get("status") not in (
                    "captured",
                    "unavailable",
                ):
                    raise ValueError("initial_visual_channel_contract_changed")
                if descriptor["status"] != "captured":
                    continue
                file = _bound_file(root, descriptor)
                with np.load(file, allow_pickle=False) as channels:
                    value = channels[descriptor["array_key"]].copy()
                if (
                    list(value.shape) != descriptor["shape"]
                    or str(value.dtype) != descriptor["dtype"]
                    or value.shape != image.shape[:2]
                    or int(np.isfinite(value).sum()) != descriptor["finite_elements"]
                    or int(value.size - np.isfinite(value).sum())
                    != descriptor["nonfinite_elements"]
                ):
                    raise ValueError("initial_visual_numeric_channel_changed")
                if (
                    channel == "instance_id_segmentation_fast"
                    and value.dtype.kind not in "ui"
                ):
                    raise ValueError("initial_visual_instance_ids_not_integral")
                arrays[channel] = value
                channel_count += 1
            sync = camera["synchronization"]
            if sync["status"] == "captured":
                before = sync["physics_before"]
                if (
                    before != sync["physics_after_observation"]
                    or before != sync["physics_after_read"]
                    or before["physics_step_index"] is None
                    or sync["render_after"] != sync["render_after_read"]
                    or sync["render_after"].get("zero_delay_active") is not True
                    or sync["render_before"].get("dispatcher_time") is None
                    or sync["render_after"].get("dispatcher_time") is None
                    or sync["render_before"]["dispatcher_time"]
                    == sync["render_after"]["dispatcher_time"]
                ):
                    raise ValueError("initial_visual_current_render_receipt_invalid")
                if "instance_id_segmentation_fast" in arrays:
                    expected = pixel_statistics(
                        arrays["instance_id_segmentation_fast"],
                        camera["channels"]["instance_id_segmentation_fast"].get(
                            "info", {}
                        ),
                        evidence["instances"],
                    )
                    if camera["objects"] != expected:
                        raise ValueError("initial_visual_pixel_statistics_changed")
                    if any(
                        obj["status"] == "captured" and obj["visible_pixel_count"] > 0
                        for obj in expected.values()
                    ):
                        bound_cameras.append(name)
            elif sync["status"] != "unavailable" or any(
                obj["status"] != "unavailable" for obj in camera["objects"].values()
            ):
                raise ValueError("initial_visual_unknown_render_claims_visibility")
    for row in evidence["assets"].values():
        metadata = row.get("metadata", {})
        if metadata.get("status") == "captured":
            _bound_file(
                root, {"path": metadata["archive_path"], "sha256": metadata["sha256"]}
            )
            metadata_count += 1
    return {
        "verified": True,
        "schema": SCHEMA,
        "episode_id": evidence["episode_id"],
        "native_step_id": 0,
        "path": "private/initial_visual_evidence.json",
        "sha256": file_sha(path),
        "cameras_with_bound_pixels": sorted(bound_cameras),
        "numeric_channels": channel_count,
        "asset_metadata_archives_verified": metadata_count,
        "readability_verified": False,
        "asset_semantics_verified": False,
    }


def read_initial_visual_evidence(root, episode_id=None):
    receipt = verify_initial_visual_evidence(root, episode_id)
    return read_json(Path(root) / receipt["path"]), receipt
