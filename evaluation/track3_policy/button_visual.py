"""B09 cap appearance and render-only publication, ported from accepted v8.

Source: capture commit 0e32df0dfcda8a74869be007ab8dffd118ab159a.
This evaluator owns only visual material inputs. Press/release, score, reward,
OOD and policy clocks remain in their existing adapters. Repeated same-scene
initialization may reuse only a material marked as owned by this module.
"""
import numpy as np

COLORS = ((1.0, 0.05, 0.05), (0.05, 0.15, 1.0), (0.05, 0.8, 0.1))
PROFILE_ID = "new7.button_cap_visual.v2"
PUBLICATION_ID = "b09.eval.cap_publication.v2"
CAP_RELATIVE_PATH = "E_button_01_13/P_457ecac1bfb05df0"
RESET_KEY = "/rtx-transient/post/dlss/forceParamReset"
ASYNC_KEYS = ("/app/asyncRendering", "/app/asyncRenderingLowLatency",
              "/omni/replicator/asyncRendering", "/exts/isaacsim.core.throttling/enable_async")


def _physics_state(root):
    from pxr import Usd
    return {str(p.GetPath()): {
        "schemas": [str(s) for s in p.GetAppliedSchemas() if "Physics" in s or "Physx" in s],
        "attributes": {a.GetName(): str(a.Get()) for a in p.GetAttributes()
                       if a.GetName().startswith(("physics:", "physx"))},
        "bindings": {r.GetName(): [str(v) for v in r.GetTargets()]
                     for r in p.GetRelationships() if "physics" in r.GetName().lower()}}
        for p in Usd.PrimRange(root)
        if any("Physics" in s or "Physx" in s for s in p.GetAppliedSchemas())}


def physics_configuration(state):
    """Exclude only measured rigid-body velocities from lifetime config checks.

    Isaac writes these USD state attributes while a pressed button rebounds.
    They must be free to change between physics steps, but remain unchanged
    across each visual write and each render-only publication fence.
    """
    return {path: {**value, "attributes": {
        key: item for key, item in value["attributes"].items()
        if key not in ("physics:velocity", "physics:angularVelocity")}}
        for path, value in state.items()}


def require_same_physics_write(before, after):
    if before != after:
        raise ValueError("button color write changed physical properties or velocities")


def _visual_bindings(root, exclude=()):
    from pxr import Usd, UsdGeom, UsdShade
    return {str(p.GetPath()): str(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPath())
            for p in Usd.PrimRange(root)
            if p.IsA(UsdGeom.Gprim) and str(p.GetPath()) not in exclude}


def require_clean_stage(stage):
    # Never create/remove a diagnostic Gprim in the production stage. A missing
    # USD node alone cannot prove the renderer has forgotten a deleted object.
    if stage.GetPrimAtPath("/World/Diagnostics"):
        raise ValueError("formal button scene contains a diagnostic subtree")


class ButtonCapVisual:
    """Bind one private visual material once; mutate only diffuseColor later."""

    def __init__(self, stage, root_path, label, native_layout_color_material=None):
        from pxr import Gf, Sdf, UsdGeom, UsdShade
        self.stage = stage
        self.root = stage.GetPrimAtPath(root_path)
        if not self.root:
            raise ValueError("button visual root is missing")
        require_clean_stage(stage)
        # SpringButton construction already applies layout.visual.color at the
        # root with strongerThanDescendants. Remove ONLY that known, owned
        # all-purpose relationship so native per-mesh housing materials resolve.
        # Never unbind all purposes or replace any physical material binding.
        physics_before_restore = _physics_state(self.root)
        self.layout_color_restoration = dict(removed=False)
        if native_layout_color_material:
            relationship = self.root.GetRelationship("material:binding")
            targets = [str(p) for p in relationship.GetTargets()] if relationship else []
            if targets == [str(native_layout_color_material)]:
                before = _visual_bindings(self.root)
                if not self.root.RemoveProperty("material:binding"):
                    raise ValueError("could not remove owned layout root color binding")
                after = _visual_bindings(self.root)
                if str(native_layout_color_material) in after.values():
                    raise ValueError("root-wide layout color still overrides native mesh materials")
                self.layout_color_restoration = dict(removed=True, relationship="material:binding",
                    native_color_material=str(native_layout_color_material), before=before, after=after)
            elif str(native_layout_color_material) in _visual_bindings(self.root).values():
                raise ValueError("layout color override is not at the expected root; inspect actual bindings")
        if _physics_state(self.root) != physics_before_restore:
            raise ValueError("restoring native housing appearance changed physics")
        self.label = label
        self.cap = stage.GetPrimAtPath(str(self.root.GetPath()) + "/" + CAP_RELATIVE_PATH)
        if not self.cap or not self.cap.IsA(UsdGeom.Mesh):
            raise ValueError("frozen SpringButton visible cap mesh is missing")
        if UsdGeom.Imageable(self.cap).ComputeVisibility() == UsdGeom.Tokens.invisible:
            raise ValueError("selected button cap is not visible")
        if UsdGeom.Imageable(self.cap).ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            raise ValueError("selected button cap is not render geometry")
        self.cap_path = str(self.cap.GetPath())
        self.physics_before = _physics_state(self.root)
        self.other_bindings = _visual_bindings(self.root, (self.cap_path,))
        material_path = str(self.root.GetPath()) + "/Looks/button_cap_state_v2"
        existing = stage.GetPrimAtPath(material_path)
        if existing and existing.GetCustomDataByKey("b09_eval_visual_owner") != PUBLICATION_ID:
            raise ValueError("button material already exists without this evaluator's ownership")
        self.material = UsdShade.Material.Define(stage, material_path)
        self.material.GetPrim().SetCustomDataByKey("b09_eval_visual_owner", PUBLICATION_ID)
        self.shader = UsdShade.Shader.Define(stage, material_path + "/Shader")
        self.shader.CreateIdAttr("UsdPreviewSurface")
        self.shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*COLORS[0]))
        self.shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
        self.shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.04, .04, .04))
        self.shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.8)
        self.shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.)
        self.shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.)
        self.shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0., 0., 0.))
        self.material.CreateSurfaceOutput().ConnectToSource(self.shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(self.cap).Bind(
            self.material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
        self.fixed_inputs = {i.GetBaseName(): str(i.Get()) for i in self.shader.GetInputs()
                             if i.GetBaseName() != "diffuseColor"}
        self.color_index = None
        self.assert_unchanged()

    def assert_unchanged(self):
        from pxr import UsdShade
        require_clean_stage(self.stage)
        if physics_configuration(_physics_state(self.root)) != physics_configuration(self.physics_before):
            raise ValueError("button visual publication changed physics properties")
        if _visual_bindings(self.root, (self.cap_path,)) != self.other_bindings:
            raise ValueError("button visual publication changed housing/collision bindings")
        actual = UsdShade.MaterialBindingAPI(self.cap).ComputeBoundMaterial()[0]
        if actual.GetPath() != self.material.GetPath():
            raise ValueError("button cap material binding was replaced")
        if {i.GetBaseName(): str(i.Get()) for i in self.shader.GetInputs()
            if i.GetBaseName() != "diffuseColor"} != self.fixed_inputs:
            raise ValueError("button color update changed fixed surface appearance")

    def set_color(self, color):
        from pxr import Gf
        index = next((i for i, c in enumerate(COLORS)
                      if np.allclose(color, c, rtol=0, atol=1e-7)), None)
        if index is None:
            raise ValueError("button color is outside the unchanged task palette")
        self.assert_unchanged()
        if index == self.color_index:
            return False
        physics_before_write = _physics_state(self.root)
        self.shader.GetInput("diffuseColor").Set(Gf.Vec3f(*COLORS[index]))
        if not np.allclose(self.shader.GetInput("diffuseColor").Get(), COLORS[index], rtol=0, atol=1e-7):
            raise ValueError("button color parameter write did not take effect")
        require_same_physics_write(physics_before_write, _physics_state(self.root))
        changed = index != self.color_index
        self.color_index = index
        return changed

    def description(self):
        return dict(label=self.label, visible_cap=self.cap_path,
                    material=str(self.material.GetPath()), shader=str(self.shader.GetPath()),
                    fixed_shader_inputs=self.fixed_inputs, preserved_other_bindings=self.other_bindings,
                    native_layout_color_restoration=self.layout_color_restoration,
                    physics_configuration_unchanged=(physics_configuration(_physics_state(self.root)) ==
                                                     physics_configuration(self.physics_before)))


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def physical_snapshot(env, index, objects):
    """Read live clocks, both robots and both physical buttons; never step."""
    sim = env.sim.sim
    lm = env.scene_manager.layout_manager
    poses, joints, velocities = {}, {}, {}
    for label, obj in objects.items():
        p, q = lm.get_instance_pose(label=label, env_idx=index, relative=False)
        poses[label] = np.r_[_array(p), _array(q)].tolist()
        joints[label] = {name: _array(info["position"]).tolist()
                         for name, info in obj.get_all_joints_info().items()}
        velocities[label] = _array(obj.get_joint_velocities()).tolist()
    robots = [{"position": _array(body.data.joint_pos[index]).tolist(),
               "velocity": _array(body.data.joint_vel[index]).tolist()}
              for body in env.robot_manager.robot_key]
    return dict(native_tick=int(env.sim._sim_step_counter),
                physics_time=float(sim.current_time),
                physics_step_index=int(sim.current_time_step_index),
                button_poses=poses, button_joints=joints,
                button_joint_velocities=velocities, robots=robots)


def require_unchanged(before, after):
    if before != after:
        raise RuntimeError("B09 render-only publication changed physical state or time")


class B09ButtonVisuals:
    """Publish real color events even when the policy loop disables rendering."""

    def __init__(self, env, index, initial_colors, emit):
        if env.task_name != "set_button_colors":
            raise ValueError("B09 visuals cannot be attached to another task")
        self.env, self.index, self.emit = env, index, emit
        self.objects, self.visuals, self.dirty = {}, {}, set()
        self.event_sequence = 0
        labels = ("left_button", "right_button")
        if len(initial_colors) != len(labels):
            raise ValueError("B09 requires two initial button colors")
        lm = env.scene_manager.layout_manager
        for label in labels:
            name = lm.get_instance_name(label=label, env_idx=index)
            obj = lm.get_scene_object(inst_name=name, env_idx=index)
            self.objects[label] = obj
            self.visuals[label] = ButtonCapVisual(obj.stage, obj.usd_prim_path, label,
                native_layout_color_material=getattr(obj, "color_material_path", None))
        self.emit(dict(kind="button_visual_binding", profile=PROFILE_ID,
                       publication_id=PUBLICATION_ID, palette=[list(c) for c in COLORS],
                       buttons=[v.description() for v in self.visuals.values()]))
        for label, color in zip(labels, initial_colors):
            self.set_color(label, color)
        # The very first policy RGB observation must use the episode's colors.
        self.publish_pending()

    def set_color(self, label, index):
        if type(index) is not int or not 0 <= index < len(COLORS):
            raise ValueError("B09 color must be a palette index")
        if self.visuals[label].set_color(COLORS[index]):
            self.event_sequence += 1
            self.dirty.add(label)
            self.emit(dict(kind="button_visual_color", publication_id=PUBLICATION_ID,
                           event_sequence=self.event_sequence, layout_label=label,
                           color=index, rgb=list(COLORS[index])))

    def publish_pending(self):
        if not self.dirty:
            return None
        import carb.settings
        import omni.usd

        settings = carb.settings.get_settings()
        before = physical_snapshot(self.env, self.index, self.objects)
        for visual in self.visuals.values():
            visual.assert_unchanged()
        for key in ASYNC_KEYS:
            settings.set(key, False)
        previous = settings.get(RESET_KEY)
        omni.usd.get_context().reset_renderer_accumulation()
        settings.set(RESET_KEY, True)
        # Same fixed native render-only fence as accepted B09 v8. This never
        # calls sim_step, timeline stepping, or an orchestrator physics step.
        for _ in range(8):
            self.env.render()
        after = physical_snapshot(self.env, self.index, self.objects)
        require_unchanged(before, after)
        if settings.get(RESET_KEY) is not False:
            raise RuntimeError("B09 renderer did not consume the one-shot history reset")
        if any(bool(settings.get(key)) for key in ASYNC_KEYS):
            raise RuntimeError("B09 synchronous camera publication did not take effect")
        for visual in self.visuals.values():
            visual.assert_unchanged()
        receipt = dict(kind="button_visual_publication", publication_id=PUBLICATION_ID,
                       through_event_sequence=self.event_sequence,
                       buttons=sorted(self.dirty), before=before, after=after,
                       fixed_render_updates=8, actual_delta_physics_steps=0,
                       history_reset=dict(before=previous, requested=True,
                                          after=False, consumed=True),
                       RGB_visibility_verdict="requires_actual_camera_pixel_audit")
        self.emit(receipt)
        self.dirty.clear()
        return receipt
