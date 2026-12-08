"""Process-local synchronization for newly authored native particle cloth.

RoboDojo creates garment prims during reload_envs, initializes their tensor
views, and only then steps PhysX. Recent Isaac Sim needs the authored particle
cloth to reach PhysX before create_particle_cloth_view can bind it. Synchronize
once before the first CUDA garment initializer, keeping the real constructor,
particle APIs, material, reset pose, and reward implementation unchanged.
"""

from contextvars import ContextVar
from functools import wraps

import numpy as np


VERSION = "agentbench.native-particle-cloth-init-sync.v2"
_reload_scope = ContextVar("agentbench_cloth_reload_scope", default=None)


class ClothInitializationInvalid(RuntimeError):
    category = "native_cloth_initialization_invalid"


def read_sdk_physics_settings(simulation_manager=None, settings=None):
    """Read actual physics flags without interpreting the array backend as GPU.

    Derive the physics device from the same flags as SimulationManager, avoiding
    its get_physics_sim_device getter's implicit setter for cudaDevice=-1.
    """
    if simulation_manager is None:
        from isaacsim.core.simulation_manager import SimulationManager

        simulation_manager = SimulationManager
    if settings is None:
        import carb

        settings = carb.settings.get_settings()
    suppressed = settings.get_as_bool("/physics/suppressReadback")
    cuda_index = settings.get_as_int("/physics/cudaDevice")
    broadphase = simulation_manager.get_broadphase_type()
    gpu_dynamics = simulation_manager.is_gpu_dynamics_enabled()
    device = (
        f"cuda:{cuda_index}"
        if suppressed and broadphase == "GPU" and gpu_dynamics and cuda_index >= 0
        else "cpu"
    )
    return dict(
        source="read-only SimulationManager and carb physics settings",
        physics_device=device,
        frontend_backend=simulation_manager.get_backend(),
        gpu_dynamics_enabled=gpu_dynamics,
        broadphase_type=broadphase,
        physics_readback_suppressed=suppressed,
        cuda_device_index=cuda_index,
        fabric_enabled=simulation_manager.is_fabric_enabled(True),
        update_particles_to_usd=settings.get_as_bool("/physics/updateParticlesToUsd"),
    )


def _validate_native_view(obj):
    view = getattr(obj, "_cloth_prim_view", None)
    physics = getattr(view, "_physics_view", None)
    if view is None or physics is None or not view.is_physics_handle_valid():
        raise ClothInitializationInvalid(
            "Native particle-cloth tensor view is unavailable"
        )
    count = getattr(physics, "count", None)
    if type(count) is not int or count != 1:
        raise ClothInitializationInvalid(
            "Single garment did not bind one native particle cloth"
        )
    positions = view.get_world_positions()
    if hasattr(positions, "detach"):
        positions = positions.detach().cpu().numpy()
    positions = np.asarray(positions)
    if (
        positions.ndim != 3
        or positions.shape[0] != 1
        or positions.shape[1] < 1
        or positions.shape[2] != 3
        or not np.isfinite(positions).all()
    ):
        raise ClothInitializationInvalid(
            "Native particle cloth has invalid live particle positions"
        )
    return dict(cloth_count=count, live_particle_count=positions.shape[1])


def install_cloth_initialization_sync(
    scene_manager_class, garment_class, *, audit=None, physics_settings_reader=None
):
    """Patch only this simulator process; audit receives initialization metadata.

    The extra unrendered synchronization is inside native reset settling, before
    the benchmark captures frame zero. It is never a policy control step, never
    a second reset, and never a fallback to static USD points or rigid geometry.
    """
    marker = "_agentbench_particle_cloth_sync_version"
    if getattr(scene_manager_class, marker, None) is not None:
        if getattr(scene_manager_class, marker) != VERSION:
            raise ClothInitializationInvalid(
                "Another cloth compatibility patch is active"
            )
        return dict(version=VERSION, process_local=True, already_installed=True)
    original_reload = scene_manager_class.reload_envs
    original_initialize = garment_class.initialize

    @wraps(original_reload)
    def reload_envs(manager, *args, **kwargs):
        token = _reload_scope.set(dict(manager=manager, synchronized=False))
        try:
            return original_reload(manager, *args, **kwargs)
        finally:
            _reload_scope.reset(token)

    @wraps(original_initialize)
    def initialize(obj, *args, **kwargs):
        scope = _reload_scope.get()
        cuda = str(getattr(obj, "_device", "")).startswith("cuda")
        if scope is None:
            return original_initialize(obj, *args, **kwargs)
        physics_settings = (
            physics_settings_reader() if physics_settings_reader else None
        )
        if physics_settings is not None and audit is not None:
            audit(
                dict(
                    event="cloth_initialization_started",
                    version=VERSION,
                    native_cloth_device=str(obj._device),
                    physics_settings=physics_settings,
                    true_particle_cloth_verified=False,
                    policy_control_steps_added=0,
                )
            )
        if not cuda:
            raise ClothInitializationInvalid(
                "CPU garment initialization would capture static USD points instead of a verified native particle-cloth view"
            )
        if physics_settings is not None and (
            not isinstance(physics_settings, dict)
            or physics_settings.get("gpu_dynamics_enabled") is not True
            or physics_settings.get("physics_readback_suppressed") is not True
            or physics_settings.get("broadphase_type") != "GPU"
            or not str(physics_settings.get("physics_device", "")).startswith("cuda")
        ):
            raise ClothInitializationInvalid(
                "Actual PhysX settings do not support the native GPU particle cloth"
            )
        sync_steps_added = 0
        if not scope["synchronized"]:
            simulator = getattr(scope["manager"], "sim", None)
            if simulator is None or not callable(getattr(simulator, "sim_step", None)):
                raise ClothInitializationInvalid(
                    "Native reload has no physics synchronization interface"
                )
            simulator.sim_step(render=False)
            scope["synchronized"] = True
            sync_steps_added = 1
        # The original constructor and initializer still own all physics. If
        # actual PhysX cloth registration remains unavailable, fail explicitly.
        result = original_initialize(obj, *args, **kwargs)
        verified = _validate_native_view(obj)
        if audit is not None:
            audit(
                dict(
                    version=VERSION,
                    mesh_prim_path=str(getattr(obj, "mesh_prim_path", "")),
                    native_reset_sync_steps=sync_steps_added,
                    policy_control_steps_added=0,
                    real_particle_cloth=True,
                    physical_material_changed=False,
                    particle_coefficients_changed=False,
                    native_cloth_device=str(obj._device),
                    physics_settings=physics_settings,
                    **verified,
                )
            )
        return result

    scene_manager_class.reload_envs = reload_envs
    garment_class.initialize = initialize
    setattr(scene_manager_class, marker, VERSION)
    return dict(
        version=VERSION,
        process_local=True,
        already_installed=False,
        physics_preserved="native particle cloth",
        max_native_reset_sync_steps_per_reload=1,
        actual_sync_steps_source="per-garment successful initialization audit",
        policy_control_steps_added=0,
    )
