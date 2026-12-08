from types import SimpleNamespace

import numpy as np
import pytest

from agentbench.runtime.cloth_compat import (
    ClothInitializationInvalid,
    install_cloth_initialization_sync,
    read_sdk_physics_settings,
)


def classes(*, garments=1, device="cuda:0", invalid=False):
    events, audits = [], []
    state = SimpleNamespace(synchronized=False)

    class Garment:
        _device = device
        mesh_prim_path = "/World/envs/env_0/garment/mesh"

        def __init__(self):
            self._cloth_prim_view = SimpleNamespace(
                _physics_view=None,
                is_physics_handle_valid=lambda: not invalid,
                get_world_positions=lambda: np.zeros((1, 4, 3)),
            )
            self.initial_points_positions = None

        def initialize(self):
            events.append("native_cloth_initialize")
            if str(self._device).startswith("cuda"):
                if not state.synchronized:
                    raise AttributeError("PhysX particle cloth was not registered")
                self._cloth_prim_view._physics_view = (
                    None if invalid else SimpleNamespace(count=1)
                )
                self.initial_points_positions = (
                    self._cloth_prim_view.get_world_positions()
                )
            return "native-initializer-result"

    class Manager:
        def __init__(self):
            def step(*, render=True):
                events.append(("native_physics_step", render))
                state.synchronized = True

            self.sim = SimpleNamespace(sim_step=step)
            self.pending_initialization = [Garment() for _ in range(garments)]

        def reload_envs(self, ids):
            events.append(("native_spawn", ids))
            for obj in self.pending_initialization:
                assert obj.initialize() == "native-initializer-result"
            self.pending_initialization.clear()
            self.sim.sim_step()
            return "native-reload-result"

    return Manager, Garment, events, audits, state


def test_cuda_garment_syncs_actual_physics_before_original_initializer_once():
    manager, garment, events, audits, _ = classes(garments=2)
    install_cloth_initialization_sync(manager, garment, audit=audits.append)
    obj = manager()
    saved = list(obj.pending_initialization)
    assert obj.reload_envs([0]) == "native-reload-result"
    assert events == [
        ("native_spawn", [0]),
        ("native_physics_step", False),
        "native_cloth_initialize",
        "native_cloth_initialize",
        ("native_physics_step", True),
    ]
    assert all(
        row["real_particle_cloth"] and row["live_particle_count"] == 4 for row in audits
    )
    assert all(row["policy_control_steps_added"] == 0 for row in audits)
    assert [row["native_reset_sync_steps"] for row in audits] == [1, 0]
    assert all(isinstance(obj.initial_points_positions, np.ndarray) for obj in saved)


def test_no_garment_scene_keeps_native_step_order_unchanged():
    manager, garment, events, audits, _ = classes(garments=0)
    install_cloth_initialization_sync(manager, garment, audit=audits.append)
    manager().reload_envs([0])
    assert events == [("native_spawn", [0]), ("native_physics_step", True)]
    assert audits == []


def test_cpu_garment_cannot_be_accepted_as_static_point_fallback():
    manager, garment, events, audits, _ = classes(device="cpu")
    install_cloth_initialization_sync(manager, garment, audit=audits.append)
    with pytest.raises(ClothInitializationInvalid, match="static USD points"):
        manager().reload_envs([0])
    assert events == [("native_spawn", [0])]
    assert audits == []


def test_real_cloth_view_still_missing_fails_instead_of_faking_geometry():
    manager, garment, _, audits, _ = classes(invalid=True)
    install_cloth_initialization_sync(manager, garment, audit=audits.append)
    with pytest.raises(ClothInitializationInvalid) as error:
        manager().reload_envs([0])
    assert error.value.category == "native_cloth_initialization_invalid"
    assert audits == []


def test_missing_sync_interface_never_skips_native_initialize():
    manager, garment, events, _, _ = classes()
    install_cloth_initialization_sync(manager, garment)
    obj = manager()
    obj.sim = None
    with pytest.raises(ClothInitializationInvalid, match="synchronization"):
        obj.reload_envs([0])
    assert events == [("native_spawn", [0])]


def test_install_is_idempotent_and_reload_context_is_cleared_after_failure():
    manager, garment, _, _, state = classes(invalid=True)
    assert (
        install_cloth_initialization_sync(manager, garment)["already_installed"]
        is False
    )
    original = manager.reload_envs
    assert (
        install_cloth_initialization_sync(manager, garment)["already_installed"] is True
    )
    assert manager.reload_envs is original
    with pytest.raises(ClothInitializationInvalid):
        manager().reload_envs([0])
    state.synchronized = False
    # Outside the reset scope the exact native failure is preserved; no step.
    with pytest.raises(AttributeError, match="not registered"):
        garment().initialize()


def physics_settings(*, gpu=True, backend="numpy"):
    class Settings:
        def get_as_bool(self, key):
            return gpu if key == "/physics/suppressReadback" else False

        def get_as_int(self, key):
            assert key == "/physics/cudaDevice"
            return 0

        def set_bool(self, *args):
            raise AssertionError("Physics setters must never be called")

    sdk = SimpleNamespace(
        get_broadphase_type=lambda: "GPU" if gpu else "MBP",
        is_gpu_dynamics_enabled=lambda: gpu,
        get_backend=lambda: backend,
        is_fabric_enabled=lambda _: gpu,
    )
    return read_sdk_physics_settings(sdk, Settings())


def test_actual_gpu_particle_settings_are_not_guessed_from_numpy_frontend():
    state = physics_settings(gpu=True, backend="numpy")
    assert state["physics_device"] == "cuda:0"
    assert state["frontend_backend"] == "numpy"
    assert state["gpu_dynamics_enabled"] and state["physics_readback_suppressed"]
    assert state["fabric_enabled"] and not state["update_particles_to_usd"]


def test_current_cuda_garment_sync_records_actual_gpu_settings_and_live_particles():
    manager, garment, _, audits, _ = classes()
    install_cloth_initialization_sync(
        manager, garment, audit=audits.append, physics_settings_reader=physics_settings
    )
    manager().reload_envs([0])
    assert audits[0]["event"] == "cloth_initialization_started"
    assert audits[0]["true_particle_cloth_verified"] is False
    assert audits[1]["real_particle_cloth"] is True
    assert audits[1]["physics_settings"]["gpu_dynamics_enabled"] is True


def test_gpu_frontend_cannot_fake_cpu_physics_as_true_particle_cloth():
    manager, garment, events, audits, _ = classes()
    install_cloth_initialization_sync(
        manager,
        garment,
        audit=audits.append,
        physics_settings_reader=lambda: physics_settings(gpu=False),
    )
    with pytest.raises(ClothInitializationInvalid, match="Actual PhysX"):
        manager().reload_envs([0])
    assert events == [("native_spawn", [0])]
    assert audits[0]["physics_settings"]["gpu_dynamics_enabled"] is False
