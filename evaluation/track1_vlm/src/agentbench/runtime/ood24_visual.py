"""Apply one frozen OOD24 visual condition to the live stage, once, before capture.

Every operation is a port of the scene owner's own condition code, named in
``OWNER_METHODS``, applied after the single native reset and before the first
policy observation. No physics step is taken; task geometry, physics materials
and the control interface are untouched. Values come only from the case's
frozen condition record. The receipt records exactly what changed.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

from ..datapaths import contract

OWNER_METHODS = {
    "lights": "stack_bowls_visual_ood.apply_stage / lighting_global_scale.apply_factor (all USD lights)",
    "uv_texture_surfaces": "arrange_ood_appearance.apply_appearance / solve_ood18_appearance.apply_appearance",
    "preview_color_surfaces": "stack_bowls_appearance_ood.apply_stage",
    "preview_color_table": "cover_visual_replay.apply (appearance)",
    "mdl_table_material": "fold_visual_evaluation.apply_official_table_material",
    "omnipbr_table_texture": "new_scenes.v5_table_texture.bind",
    "sop_appearance": "stack_bowls_sop_campaign.apply_appearance + official_textured_material.mdl_surface",
    "primitive_distractors": "four_main_eval_visual.apply_and_record (V5)",
    "asset_distractors": "official_visual_clutter.add_official_assets",
    "reference_distractors": "pack_mixed_evaluation_visual.apply (clutter) / match_evaluation_visual.place_static_clutter",
    "room_uv_texture": "match_evaluation_visual.apply_live (appearance)",
}


class OOD24VisualError(ValueError):
    """A frozen OOD condition cannot be applied exactly as recorded."""


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _checked(ref):
    """Bound files (textures, MDL, USD assets) must still have their frozen bytes."""
    if not isinstance(ref, dict) or not ref.get("path"):
        raise OOD24VisualError("ood24_asset_reference_invalid")
    if ref.get("sha256") and _sha(ref["path"]) != ref["sha256"]:
        raise OOD24VisualError("ood24_asset_bytes_changed: " + ref["path"])
    return ref["path"]


# ------------------------------------------------------ render calibration

# The evaluation24 recordings were rendered by each scene owner's recorder.
# Our locked runtime renders the same stage differently in two measured ways:
# (1) a scaled light changes the image much less (and its lighting cache
# converges over ~1000 frames), (2) render-purpose-only ("full") material
# bindings are not displayed. This evaluation-side table, separate from the
# frozen scene manifest, holds per-case corrections measured against each
# case's own recorded frame 0, with their evidence. Values are applied as
# recorded here and reported in the condition receipt.
RENDER_CALIBRATION_PATH = contract("ood24.render-calibration.v1.json")
LIGHT_REFRESH_FRAMES = 64


def render_calibration(case_id):
    """{op_index: row} for one case; empty when the case has no correction."""
    if not RENDER_CALIBRATION_PATH.is_file():
        return {}
    table = json.loads(RENDER_CALIBRATION_PATH.read_text())
    rows = [r for r in table["rows"] if r["case_id"] == case_id]
    found = {}
    for row in rows:
        if row["op_index"] in found:
            raise OOD24VisualError("ood24_render_calibration_duplicate: " + case_id)
        found[row["op_index"]] = row
    return found


def head_luma(env):
    """Mean Rec.601 luma of the live head-camera observation (calibration only)."""
    import numpy as np
    obs = env.obs_manager.get_obs()

    def find(value, path=""):
        if isinstance(value, dict):
            for key, item in value.items():
                hit = find(item, f"{path}/{key}")
                if hit is not None:
                    return hit
        elif hasattr(value, "shape") and len(value.shape) >= 3 and "cam_head" in path:
            return value
        return None

    image = find(obs)
    if image is None:
        raise OOD24VisualError("ood24_head_observation_missing")
    rgb = np.asarray(image.cpu() if hasattr(image, "cpu") else image, dtype=float).reshape(-1, image.shape[-1])[:, :3]
    mean = rgb.mean(0)
    return float(0.299 * mean[0] + 0.587 * mean[1] + 0.114 * mean[2])


# ----------------------------------------------------------------- lights


def light_inventory(stage):
    from pxr import UsdLux
    rows = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdLux.LightAPI):
            api = UsdLux.LightAPI(prim)
            rows.append(dict(path=str(prim.GetPath()), type=prim.GetTypeName(),
                             intensity=float(api.GetIntensityAttr().Get()),
                             exposure=float(api.GetExposureAttr().Get() or 0.0)))
    if not rows:
        raise OOD24VisualError("ood24_stage_has_no_lights")
    return rows


def match_light(target, inventory):
    """A recorded light is the same native light: exact path, or type plus stable suffix."""
    if target.get("path"):
        found = [r for r in inventory if r["path"] == target["path"]]
    else:
        found = [r for r in inventory if r["path"].endswith(target["suffix"])
                 and (target.get("type") in (None, r["type"]))]
    if len(found) != 1:
        raise OOD24VisualError("ood24_recorded_light_not_unique: " + json.dumps(target))
    return found[0]


def plan_lights(op, inventory):
    """Return {path: intensity}; pure so it is testable without a simulator."""
    if op["mode"] == "scale":
        factor = float(op["factor"])
        if not 0 < factor <= 2:
            raise OOD24VisualError("ood24_light_factor_out_of_range")
        plan = {row["path"]: row["intensity"] * factor for row in inventory}
        for target in op.get("expected") or []:
            row = match_light(target, inventory)
            if abs(plan[row["path"]] - target["intensity"]) > 1e-3 * max(1.0, target["intensity"]):
                raise OOD24VisualError("ood24_scaled_light_differs_from_recording: " + row["path"])
        return plan
    if op["mode"] == "set":
        plan = {}
        for target in op["targets"]:
            row = match_light(target, inventory)
            plan[row["path"]] = float(target["intensity"])
        missing = [r["path"] for r in inventory if r["path"] not in plan]
        if missing:
            raise OOD24VisualError("ood24_recording_omits_live_lights: " + ", ".join(missing))
        return plan
    raise OOD24VisualError("ood24_light_mode_invalid")


def baseline_differences(op, inventory):
    rows = []
    for target in op.get("baseline") or []:
        row = match_light(target, inventory)
        if abs(row["intensity"] - target["intensity"]) > 1e-3 * max(1.0, target["intensity"]):
            rows.append(dict(path=row["path"], live=row["intensity"], recorded_baseline=target["intensity"]))
    return rows


def _set_lights(stage, values):
    from pxr import UsdLux
    for path, value in values.items():
        UsdLux.LightAPI(stage.GetPrimAtPath(path)).GetIntensityAttr().Set(float(value))


def refresh_lights(env, stage, values, frames=LIGHT_REFRESH_FRAMES):
    """Switch lights off for one frame, then to ``values`` and let it settle.

    Without the off frame the renderer's lighting cache keeps the previous
    illumination for ~1000 frames; with it the new level holds within ~64.
    """
    _set_lights(stage, {path: 0.0 for path in values})
    env.render()
    _set_lights(stage, values)
    for _ in range(frames):
        env.render()
    return frames + 1


def calibrate_light_factor(env, stage, base, target_luma, *, steps=8, frames=48):
    """Bisect a uniform factor on the live lights so the head image matches."""
    lo, hi, curve = 0.02, 3.0, []
    for _ in range(steps):
        mid = (lo * hi) ** 0.5
        refresh_lights(env, stage, {p: v * mid for p, v in base.items()}, frames)
        value = head_luma(env)
        curve.append([mid, value])
        lo, hi = (mid, hi) if value < target_luma else (lo, mid)
    factor = min(curve, key=lambda row: abs(row[1] - target_luma))[0]
    return factor, curve


def apply_lights(env, stage, op, calibration=None, calibrate=None):
    before = light_inventory(stage)
    plan = plan_lights(op, before)  # nominal recorded values; still checked against the recording
    base = {row["path"]: row["intensity"] for row in before}
    applied, render_calls, measured = plan, 0, None
    if calibrate is not None:
        factor, curve = calibrate_light_factor(env, stage, base, calibrate["luma"])
        measured = dict(target=calibrate, factor=factor, curve=curve)
        calibration = dict(kind="light_scale", factor=factor)
    if calibration is not None:
        if calibration.get("kind") != "light_scale" or not 0 < float(calibration["factor"]) <= 3:
            raise OOD24VisualError("ood24_light_calibration_invalid")
        applied = {path: value * float(calibration["factor"]) for path, value in base.items()}
    render_calls = refresh_lights(env, stage, applied)
    after = light_inventory(stage)
    for row in after:
        if abs(row["intensity"] - applied[row["path"]]) > 1e-4 * max(1.0, applied[row["path"]]):
            raise OOD24VisualError("ood24_light_readback_failed: " + row["path"])
    result = dict(before=before, nominal_plan=plan, after=after, render_calls=render_calls,
                  baseline_differences=baseline_differences(op, before))
    if calibration is not None:
        result["render_calibration"] = calibration
    if measured is not None:
        measured["achieved_luma"] = head_luma(env)
        result["calibration_measurement"] = measured
    return result


# ------------------------------------------------------------- appearance


def _surface_roots(env):
    return {"table": [str(env.scene_manager._tables[0].prim_path)],
            "room": [str(env.scene_manager._rooms[0].prim_path)]}


def apply_uv_texture_surfaces(env, stage, op):
    """arrange_ood_appearance.apply_appearance: UV-mapped textures on table and room."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    roots = deepcopy(op.get("recorded_roots")) or _surface_roots(env)
    purpose = (UsdShade.Tokens.full if op.get("render_purpose_only") and op.get("bind_purpose") != "all"
               else UsdShade.Tokens.allPurpose)
    bindings = []
    for name in ("table", "room"):
        path = _checked(op["textures"][name])
        material = UsdShade.Material.Define(stage, f"/World/OODMaterials/{name}")
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
        texture = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Texture"))
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(Path(path).resolve())))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        reader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("UV"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        count = 0
        for root_path in roots[name]:
            root = stage.GetPrimAtPath(root_path)
            if not root.IsValid():
                raise OOD24VisualError("ood24_appearance_root_missing: " + root_path)
            for prim in Usd.PrimRange(root):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                mesh = UsdGeom.Mesh(prim)
                points = mesh.GetPointsAttr().Get()
                if not points:
                    continue
                spans = [max(p[i] for p in points) - min(p[i] for p in points) for i in range(3)]
                axes = sorted(range(3), key=lambda i: spans[i], reverse=True)[:2]
                coords = [Gf.Vec2f(float(p[axes[0]]) * 4, float(p[axes[1]]) * 4) for p in points]
                st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                             UsdGeom.Tokens.vertex)
                st.Set(coords)
                st.BlockIndices()
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants, purpose)
                count += 1
            UsdShade.MaterialBindingAPI.Apply(root).Bind(material, UsdShade.Tokens.strongerThanDescendants, purpose)
        if not count:
            raise OOD24VisualError(f"ood24_no_{name}_meshes_received_texture")
        bindings.append(dict(surface=name, roots=roots[name], mesh_count=count, texture=op["textures"][name]))
    return dict(bindings=bindings, purpose=str(purpose))


def apply_preview_color_surfaces(env, stage, op):
    """stack_bowls_appearance_ood.apply_stage: solid preview colours on table and room."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
    roots = _surface_roots(env)
    bindings = []
    for name in ("table", "room"):
        material = UsdShade.Material.Define(stage, f"/World/OOD65Appearance/{name}")
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*op["colors"][name]))
        for attr in ("roughness", "metallic", "opacity"):
            shader.CreateInput(attr, Sdf.ValueTypeNames.Float).Set(float(op[attr]))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        count = 0
        root = stage.GetPrimAtPath(roots[name][0])
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)
                count += 1
        UsdShade.MaterialBindingAPI.Apply(root).Bind(material, UsdShade.Tokens.strongerThanDescendants)
        if not count:
            raise OOD24VisualError(f"ood24_no_{name}_meshes_received_colour")
        bindings.append(dict(surface=name, root=roots[name][0], mesh_count=count, color=op["colors"][name]))
    return dict(bindings=bindings)


def apply_preview_color_table(env, stage, op):
    """cover_visual_replay.apply: table-only preview colour, physics binding preserved."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    material = UsdShade.Material.Define(stage, "/World/CoverEvaluationAppearance/table")
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*op["color"]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(op["roughness"]))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    rows = []
    for obj in env.scene_manager._tables:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(obj.prim_path)):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            api = UsdShade.MaterialBindingAPI.Apply(prim)
            physics_before = None
            if op.get("preserve_physics_binding"):
                native = api.ComputeBoundMaterial("physics")[0]
                if native and native.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
                    physics_before = str(native.GetPath())
                    api.Bind(native, UsdShade.Tokens.strongerThanDescendants, "physics")
                api.Bind(material, UsdShade.Tokens.strongerThanDescendants, UsdShade.Tokens.allPurpose)
                effective = api.ComputeBoundMaterial("physics")[0]
                physics_after = (str(effective.GetPath()) if effective and effective.GetPrim().HasAPI(UsdPhysics.MaterialAPI)
                                 else None)
                if physics_after != physics_before:
                    raise OOD24VisualError("ood24_table_physics_material_changed")
            else:
                api.Bind(material, UsdShade.Tokens.strongerThanDescendants, UsdShade.Tokens.full)
            rows.append(str(prim.GetPath()))
    if not rows:
        raise OOD24VisualError("ood24_no_table_meshes")
    return dict(meshes=rows, color=op["color"])


def apply_mdl_table_material(env, stage, op):
    """fold_visual_evaluation.apply_official_table_material."""
    from isaacsim.replicator.behavior.utils.scene_utils import create_mdl_material
    from pxr import Usd, UsdGeom, UsdShade
    for value in (op.get("dependencies") or {}).values():
        _checked(value)
    mdl = Path(_checked(op["mdl"]))
    target = "/World/OODMaterials/table"
    create_mdl_material(str(mdl), mdl.stem, target)
    material = UsdShade.Material(stage.GetPrimAtPath(target))
    if not material:
        raise OOD24VisualError("ood24_mdl_material_not_created")
    count = 0
    for obj in env.scene_manager._tables:
        root = stage.GetPrimAtPath(obj.prim_path)
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh) or prim == root:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants,
                                                             UsdShade.Tokens.full)
                count += int(prim.IsA(UsdGeom.Mesh))
    if not count:
        raise OOD24VisualError("ood24_no_table_meshes")
    return dict(mesh_count=count, mdl=op["mdl"])


def task_table_meshes(stage, task_labels):
    """new7 mesh_selector task_table_meshes_v1."""
    from pxr import UsdGeom
    return [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)
            and "table" in str(p.GetPath()).lower()
            and not any(label.lower() in str(p.GetPath()).lower() for label in task_labels)]


def apply_omnipbr_table_texture(env, stage, op, task_labels):
    """new_scenes.v5_table_texture.bind: OmniPBR with a pinned official texture."""
    from pxr import Gf, Sdf, UsdShade
    if op.get("mesh_selector") not in (None, "task_table_meshes_v1"):
        raise OOD24VisualError("ood24_mesh_selector_unknown")
    texture, source = _checked(op["texture"]), _checked(op["mdl_source"])
    for dependency in op.get("mdl_dependencies", []):
        _checked(dependency)
    paths = task_table_meshes(stage, task_labels)
    if not paths:
        raise OOD24VisualError("ood24_no_table_meshes")
    root = "/World/EvalVisualCondition/TableV5"
    material = UsdShade.Material.Define(stage, root)
    shader = UsdShade.Shader.Define(stage, root + "/OmniPBR")
    shader.CreateIdAttr("OmniPBR")
    shader.SetSourceAsset(Sdf.AssetPath(source), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    for name, value in [("diffuse_color_constant", [1., 1., 1.]), ("diffuse_tint", [1., 1., 1.]), ("emissive_color", [0., 0., 0.])]:
        shader.CreateInput(name, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*value))
    for name, value in [("reflection_roughness_constant", .8), ("metallic_constant", 0.), ("emissive_intensity", 0.),
                        ("albedo_brightness", 1.)]:
        shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(value)
    shader.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(False)
    shader.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
    out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    surface = material.CreateSurfaceOutput("mdl")
    if not surface.CanConnect(out):
        raise OOD24VisualError("ood24_invalid_mdl_graph")
    surface.ConnectToSource(out)
    rows = []
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
        actual = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if actual.GetPath() != material.GetPath():
            raise OOD24VisualError("ood24_ineffective_table_texture_binding")
        rows.append(path)
    return dict(meshes=rows, texture=op["texture"])


def _sop_group(path):
    parts = [p.lower() for p in str(path).split("/")]
    if "table" in parts:
        return "table"
    lowered = str(path).lower()
    if "room" in lowered and not any(x in lowered for x in ("floor", "florr", "ground", "table", "bowl")):
        return "background"
    return None


def _sop_mdl_surface(stage, material, root, renderer, cfg, texture, rgb):
    """official_textured_material.mdl_surface."""
    from pxr import Gf, Sdf, UsdShade
    if renderer is None:
        return None
    _checked(renderer["source"])
    for item in renderer.get("dependencies", []):
        _checked(item)
    shader = UsdShade.Shader.Define(stage, root + "/Material/OmniPBR")
    shader.CreateIdAttr("OmniPBR")
    shader.SetSourceAsset(Sdf.AssetPath(renderer["source"]["path"]), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(rgb if rgb is not None else [1., 1., 1.])))
    shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(cfg.get("diffuse_tint") or [1., 1., 1.])))
    shader.CreateInput("albedo_brightness", Sdf.ValueTypeNames.Float).Set(float(cfg.get("albedo_brightness") or 1.))
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(.8)
    shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.)
    shader.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(False)
    shader.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.))
    shader.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(0.)
    shader.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool).Set(False)
    if texture is not None:
        shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture["path"]))
    normal = cfg.get("normal_texture")
    if normal is not None:
        _checked(normal)
        shader.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(normal["path"]))
        shader.CreateInput("bump_factor", Sdf.ValueTypeNames.Float).Set(1.)
    out = shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    if not material.CreateSurfaceOutput("mdl").CanConnect(out):
        raise OOD24VisualError("ood24_invalid_mdl_material")
    material.CreateSurfaceOutput("mdl").ConnectToSource(out)
    return str(shader.GetPath())


def _sop_bind(stage, prim, material, group):
    from pxr import Usd, UsdGeom, UsdShade
    api = UsdShade.MaterialBindingAPI(prim)
    old, relationship = api.ComputeBoundMaterial()
    authority = prim
    if relationship and UsdShade.MaterialBindingAPI.GetMaterialBindingStrength(relationship) == UsdShade.Tokens.strongerThanDescendants:
        authority = relationship.GetPrim()
        meshes = [p for p in Usd.PrimRange(authority) if p.IsA(UsdGeom.Mesh)]
        if not meshes or any(_sop_group(p.GetPath()) != group for p in meshes):
            raise OOD24VisualError("ood24_strong_material_authority_includes_protected_surfaces")
    UsdShade.MaterialBindingAPI.Apply(authority).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
    resolved, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not resolved or resolved.GetPath() != material.GetPath():
        raise OOD24VisualError("ood24_new_visual_material_not_effective")
    return dict(mesh=str(prim.GetPath()), authority=str(authority.GetPath()))


def sop_options(options):
    """One schema for the owners' SOP appearance option spellings.

    Some owners name the surfaces background_/tabletop_ and list them as
    required_surfaces; their recordings show both surfaces textured (palette
    fields there are unused alternatives). Map them onto texture/table_texture.
    """
    out = dict(options)
    if "texture" not in out and "background_texture" in out:
        out["texture"] = out["background_texture"]
    if "table_texture" not in out and "tabletop_texture" in out:
        out["table_texture"] = out["tabletop_texture"]
    if "table_normal_texture" not in out and "tabletop_normal_texture" in out:
        out["table_normal_texture"] = out["tabletop_normal_texture"]
    if "replace_surfaces" not in out:
        surfaces = out.get("required_surfaces")
        if surfaces is None and "texture" in out and "table_texture" in out:
            surfaces = ["background", "table"]
        if surfaces is not None:
            out["replace_surfaces"] = ["table" if s == "tabletop" else s for s in surfaces]
    return out


def apply_sop_appearance(env, stage, op):
    """stack_bowls_sop_campaign.apply_appearance."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    options = sop_options(op["options"])
    required = options.get("replace_surfaces", ["background"])
    table_rgb = op.get("table_color")
    materials, rows = {}, []
    for group in required:
        solid = group == "table" and "table_color_distribution" in options
        texture = None if solid else (options["texture"] if group == "background" else options["table_texture"])
        if texture is not None:
            _checked(texture)
        if solid and (table_rgb is None or len(table_rgb) != 3):
            raise OOD24VisualError("ood24_sop_table_colour_missing")
        root = "/World/envs/env_0/SOPAppearance/" + group
        material = UsdShade.Material.Define(stage, root + "/Material")
        shader = UsdShade.Shader.Define(stage, root + "/Material/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.8)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.)
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0))
        if solid:
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*table_rgb))
        else:
            tex = UsdShade.Shader.Define(stage, root + "/Material/Texture")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture["path"]))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            reader = UsdShade.Shader.Define(stage, root + "/Material/UV")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        cfg = dict(diffuse_tint=op.get("diffuse_tint"), albedo_brightness=op.get("albedo_brightness"),
                   normal_texture=options.get(group + "_normal_texture"))
        _sop_mdl_surface(stage, material, root, op.get("appearance_renderer"), cfg, texture,
                         table_rgb if solid else None)
        materials[group] = material
    groups = {g: [] for g in materials}
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdGeom.Mesh):
            group = _sop_group(prim.GetPath())
            if group in materials:
                rows.append(_sop_bind(stage, prim, materials[group], group))
                groups[group].append(str(prim.GetPath()))
    for group in required:
        if not groups.get(group):
            raise OOD24VisualError("ood24_no_sop_" + group + "_mesh")
    return dict(groups=groups, bindings=rows)


# ---------------------------------------------------------- distractors


def _disable_physics(root):
    from pxr import Usd, UsdPhysics
    disabled = []
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            disabled.append(str(prim.GetPath()))
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            disabled.append(str(prim.GetPath()))
    return disabled


def apply_primitive_distractors(env, stage, op):
    """four_main_eval_visual V5: static decorative cubes/spheres, no physics APIs."""
    from pxr import Gf, UsdGeom
    rows = []
    for item in op["items"]:
        path = op.get("prefix", "/World/Eval90Distractors") + "/" + item["name"]
        if stage.GetPrimAtPath(path):
            raise OOD24VisualError("ood24_distractor_prim_exists")
        geom = UsdGeom.Cube.Define(stage, path) if item["shape"] == "cube" else UsdGeom.Sphere.Define(stage, path)
        if item["shape"] == "cube":
            geom.GetSizeAttr().Set(1.)
        else:
            geom.GetRadiusAttr().Set(.5)
        xform = UsdGeom.Xformable(geom.GetPrim())
        xform.AddTranslateOp().Set(Gf.Vec3d(*item["position"]))
        xform.AddScaleOp().Set(Gf.Vec3f(*item["scale"]))
        UsdGeom.Gprim(geom).GetDisplayColorAttr().Set([Gf.Vec3f(*item["color"])])
        rows.append(path)
    return dict(prims=rows)


def _recipe_rotation(item):
    import numpy as np
    if "orientation_wxyz" in item:
        from scipy.spatial.transform import Rotation
        q = np.asarray(item["orientation_wxyz"], float)
        return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    angle = np.deg2rad(float(item.get("yaw_deg", 0.)))
    return np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.]])


def apply_asset_distractors(env, stage, op):
    """official_visual_clutter.add_official_assets: native clutter meshes, visual only."""
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom
    prefix = op.get("prefix", "/World/OOD24Clutter")
    rows = []
    for i, item in enumerate(op["items"]):
        asset_path = _checked(item["asset"])
        root = UsdGeom.Xform.Define(stage, prefix + "/" + item.get("id", "item_" + str(i)))
        root.GetPrim().CreateAttribute("ood24:assetPath", Sdf.ValueTypeNames.String).Set(asset_path)
        root.AddTranslateOp().Set(Gf.Vec3d(*item["position"]))
        normalize = UsdGeom.Xform.Define(stage, str(root.GetPath()) + "/Normalize")
        asset = stage.DefinePrim(str(normalize.GetPath()) + "/Asset")
        asset.GetReferences().AddReference(asset_path)
        cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=False)
        native = item.get("scale_policy") == "asset_native_units.v1"
        bounds = (cache.ComputeRelativeBound(asset, normalize.GetPrim()) if native
                  else cache.ComputeLocalBound(asset)).ComputeAlignedRange()
        lo, hi = np.array(bounds.GetMin()), np.array(bounds.GetMax())
        extent = hi - lo
        if not np.all(np.isfinite(extent)) or extent.max() <= 0:
            raise OOD24VisualError("ood24_clutter_asset_bounds_invalid")
        rotated = np.abs(_recipe_rotation(item)) @ extent
        if native:
            native_stage = Usd.Stage.Open(asset_path)
            scale = float(UsdGeom.GetStageMetersPerUnit(native_stage)) / float(UsdGeom.GetStageMetersPerUnit(stage))
            if not np.allclose(extent * scale, item["native_extent_m"], atol=2e-5, rtol=0):
                raise OOD24VisualError("ood24_clutter_native_dimensions_changed")
        else:
            scale = float(item["size"]) / float(rotated.max()) * .98
        offset = -.5 * (lo + hi) * scale
        if "surface_z_m" in item and not native:
            offset[2] = float(item["surface_z_m"]) - float(item["position"][2]) - lo[2] * scale
        if "orientation_wxyz" in item:
            q = item["orientation_wxyz"]
            root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(q[0]), Gf.Vec3d(*q[1:])))
        elif item.get("yaw_deg"):
            root.AddRotateZOp().Set(float(item["yaw_deg"]))
        normalize.AddTranslateOp().Set(Gf.Vec3d(*offset))
        normalize.AddScaleOp().Set(Gf.Vec3f(scale))
        disabled = _disable_physics(asset)
        rows.append(dict(path=str(root.GetPath()), asset=asset_path, physics_disabled=disabled))
    return dict(prims=rows)


def apply_reference_distractors(env, stage, op):
    """Native meshes at native scale, translate (+yaw or identity orient), visual only.

    pack_mixed_evaluation_visual: translate + rotateZ(yaw), collision and rigid
    body disabled. match_evaluation_visual.place_static_clutter: translate +
    identity orient in the referenced precision, rigid body disabled only.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    prefix = op.get("prefix", "/World/PackEvaluationClutter")
    rows = []
    for i, item in enumerate(op["items"]):
        path = f"{prefix}/{item.get('label') or 'item_%d' % i}"
        prim = stage.DefinePrim(path, "Xform")
        prim.GetReferences().AddReference(_checked(item["asset"]))
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(*item["position"]))
        if op.get("orient") == "identity_preserving_precision":
            existing = prim.GetAttribute("xformOp:orient")
            name = str(existing.GetTypeName()) if existing else "quatf"
            precision, quat = {"quatd": (UsdGeom.XformOp.PrecisionDouble, Gf.Quatd),
                               "quatf": (UsdGeom.XformOp.PrecisionFloat, Gf.Quatf),
                               "quath": (UsdGeom.XformOp.PrecisionHalf, Gf.Quath)}[name]
            xform.AddOrientOp(precision=precision).Set(quat(1.))
        elif item.get("yaw_deg") is not None:
            xform.AddRotateZOp().Set(float(item["yaw_deg"]))
        if op.get("physics") == "rigid_body_disabled_only":
            disabled = []
            for child in Usd.PrimRange(prim):
                if child.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(child).CreateRigidBodyEnabledAttr().Set(False)
                    disabled.append(str(child.GetPath()))
        else:
            disabled = _disable_physics(prim)
        rows.append(dict(path=path, physics_disabled=disabled))
    return dict(prims=rows)


def apply_room_uv_texture(env, stage, op):
    """match_evaluation_visual appearance: one UV texture on every native room mesh."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade
    texture = _checked(op["texture"])
    material = UsdShade.Material.Define(stage, "/World/MatchEvalMaterials/scene")
    surface = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.8)
    tex = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Texture"))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    uv = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("UV"))
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    bindings = []
    for prim in list(stage.Traverse()):
        path = str(prim.GetPath())
        if not path.startswith(op.get("mesh_prefix", "/World/envs/env_0/Rooms/")) or not prim.IsA(UsdGeom.Mesh):
            continue
        points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if not points:
            continue
        spans = [max(p[i] for p in points) - min(p[i] for p in points) for i in range(3)]
        axes = sorted(range(3), key=lambda i: spans[i], reverse=True)[:2]
        coords = [Gf.Vec2f(float(p[axes[0]]) * 4, float(p[axes[1]]) * 4) for p in points]
        st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(coords)
        st.BlockIndices()
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants, UsdShade.Tokens.full)
        bindings.append(path)
    if not bindings:
        raise OOD24VisualError("ood24_no_room_meshes_received_texture")
    recorded = op.get("recorded_bindings")
    return dict(meshes=bindings, recorded_mesh_count=len(recorded) if recorded else None)


APPLY = {
    "uv_texture_surfaces": apply_uv_texture_surfaces,
    "preview_color_surfaces": apply_preview_color_surfaces,
    "preview_color_table": apply_preview_color_table,
    "mdl_table_material": apply_mdl_table_material,
    "sop_appearance": apply_sop_appearance,
    "primitive_distractors": apply_primitive_distractors,
    "asset_distractors": apply_asset_distractors,
    "reference_distractors": apply_reference_distractors,
    "room_uv_texture": apply_room_uv_texture,
}


def task_labels_from_layout(layout):
    labels = []
    for kind in ("Rigid", "Articulation"):
        for rows in (layout.get(kind) or {}).values():
            for row in rows if isinstance(rows, list) else [rows]:
                if isinstance(row, dict) and row.get("label"):
                    labels.append(row["label"])
    return labels


def _clock(env):
    sim = getattr(env.sim, "sim", env.sim)
    return [int(sim.current_time_step_index), float(sim.current_time)]


def apply_condition(env, condition, output, *, layout):
    """Apply the case's frozen stage operations once; return the written receipt."""
    import omni.usd
    output = Path(output)
    receipt_path = output / "ood24_visual_condition.json"
    if receipt_path.exists():
        raise OOD24VisualError("ood24_condition_applied_twice")
    stage = omni.usd.get_context().get_stage()
    before_clock = _clock(env)
    corrections = render_calibration(condition["case_id"])
    targets = os.environ.get("AGENTBENCH_OOD24_CALIBRATE_LIGHTS")  # calibration captures only
    target = json.loads(Path(targets).read_text()).get(condition["case_id"]) if targets else None
    results = []
    for index, original in enumerate(condition.get("stage_ops", [])):
        op, correction = dict(original), corrections.get(index)
        if correction is not None and correction["op"] != op["op"]:
            raise OOD24VisualError("ood24_render_calibration_op_mismatch")
        if correction is not None and correction["kind"] == "bind_purpose":
            op["bind_purpose"] = correction["value"]
        kind = op["op"]
        if kind == "lights":
            result = apply_lights(env, stage, op,
                                  calibration=None if target else correction, calibrate=target)
        elif kind == "omnipbr_table_texture":
            result = apply_omnipbr_table_texture(env, stage, op, task_labels_from_layout(layout))
        elif kind in APPLY:
            result = APPLY[kind](env, stage, op)
        else:
            raise OOD24VisualError("ood24_stage_operation_not_ported: " + kind)
        results.append(dict(op=kind, owner_method=OWNER_METHODS.get(kind), result=result,
                            **({"render_calibration": correction} if correction is not None else {})))
    for _ in range(12):
        env.render()
    after_clock = _clock(env)
    if after_clock != before_clock:
        raise OOD24VisualError("ood24_visual_condition_advanced_physics")
    receipt = dict(schema="agentbench.ood24.visual-condition-receipt.v1", case_id=condition["case_id"],
                   family=condition["family"], axis=condition["axis"], operations=results,
                   render_calibration_sha256=_sha(RENDER_CALIBRATION_PATH) if RENDER_CALIBRATION_PATH.is_file() else None,
                   calibration_capture=target is not None,
                   config_edits=condition.get("config_edits", []), case_borne=condition.get("case_borne", []),
                   physics_clock_before=before_clock, physics_clock_after=after_clock,
                   physics_steps_added=0, render_calls=12)
    with receipt_path.open("x") as stream:
        json.dump(receipt, stream, indent=1, default=str)
        stream.write("\n")
    return receipt


def apply_config_edits(runtime, edits):
    """Return a copy of the runtime config with the case's camera edits applied."""
    value = deepcopy(runtime)
    for edit in edits:
        node = value
        parts = edit["path"].split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = deepcopy(edit["value"])
    return value


# The locked ID24 runtimes collect RGB only. Some evaluation24 recordings
# (Arrange) also asked their recorder for instance segmentation, which the
# locked observation manager cannot collect. It is a recorder output, not
# scene, physics or RGB state, so it is dropped with a receipt.
COLLECTED_ANNOTATORS = frozenset({"rgb"})


def drop_uncollected_annotators(runtime):
    """Return (runtime copy without non-RGB camera annotators, dropped rows)."""
    value, dropped = deepcopy(runtime), []
    for camera, entries in sorted(((value.get("camera") or {}).get("annotator") or {}).items()):
        if not isinstance(entries, dict):
            continue
        for name in sorted(entries):
            entry = entries[name]
            if isinstance(entry, dict) and "type" in entry and entry["type"] not in COLLECTED_ANNOTATORS:
                dropped.append({"camera": camera, "name": name, "annotator": entries.pop(name)})
    return value, dropped
