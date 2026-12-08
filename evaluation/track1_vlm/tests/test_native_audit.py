"""Real journal regressions for simulator compatibility audit callbacks."""

import copy
from types import SimpleNamespace

import pytest

from agentbench.runtime.cloth_compat import install_cloth_initialization_sync
from agentbench.runtime.server import append_native_audit
from agentbench.storage import Journal


@pytest.mark.parametrize(
    "payload,expected",
    [
        (
            {
                "event": "cloth_initialization_started",
                "physics_settings": {"device": "cuda:0"},
            },
            {
                "native_phase": "cloth_initialization_started",
                "physics_settings": {"device": "cuda:0"},
            },
        ),
        ({"native_reset_sync_steps": 1}, {"native_reset_sync_steps": 1}),
    ],
)
def test_native_payload_has_separate_journal_event_and_is_never_mutated(
    payload, expected, tmp_path
):
    original = copy.deepcopy(payload)
    journal = Journal(tmp_path / "events.ndjson")
    row = append_native_audit(journal, "native_cloth_initialization", payload)
    assert payload == original
    assert row["event"] == "native_cloth_initialization"
    assert row["metadata"] == expected
    assert Journal.verify(journal.path) == [row]


def test_started_and_verified_phases_keep_neighboring_hash_chain_and_sync_counts(
    tmp_path,
):
    journal = Journal(tmp_path / "events.ndjson")
    started = {
        "event": "cloth_initialization_started",
        "physics_settings": {"gpu_dynamics_enabled": True, "physics_device": "cuda:0"},
        "true_particle_cloth_verified": False,
        "policy_control_steps_added": 0,
    }
    verified = {
        "real_particle_cloth": True,
        "native_reset_sync_steps": 1,
        "live_particle_count": 1234,
        "policy_control_steps_added": 0,
    }
    original = copy.deepcopy((started, verified))
    append_native_audit(journal, "native_cloth_initialization", started)
    append_native_audit(journal, "native_cloth_initialization", verified)
    rows = Journal.verify(journal.path)
    assert [row["index"] for row in rows] == [0, 1]
    assert rows[1]["previous_sha256"] == rows[0]["sha256"]
    assert rows[0]["metadata"]["native_phase"] == "cloth_initialization_started"
    assert rows[0]["metadata"]["true_particle_cloth_verified"] is False
    assert rows[1]["metadata"]["native_reset_sync_steps"] == 1
    assert rows[1]["metadata"]["live_particle_count"] == 1234
    assert (started, verified) == original


def test_articulation_callback_uses_the_same_bridge_without_changing_metadata(tmp_path):
    journal = Journal(tmp_path / "events.ndjson")
    payload = {
        "event": "articulation_dof_metadata_host_copy",
        "num_dof": 4,
        "native_view_replaced": False,
        "joint_commands_changed": False,
        "policy_control_steps_added": 0,
    }
    original = copy.deepcopy(payload)
    append_native_audit(journal, "native_articulation_metadata", payload)
    row = Journal.verify(journal.path)[0]
    assert row["event"] == "native_articulation_metadata"
    assert row["metadata"]["native_phase"] == "articulation_dof_metadata_host_copy"
    assert row["metadata"]["num_dof"] == 4
    assert payload == original


def test_native_initializer_failure_preserves_started_physics_flags_in_actual_journal(
    tmp_path,
):
    journal = Journal(tmp_path / "events.ndjson")
    order = []
    native_failure = RuntimeError("actual native particle registration failure")
    settings = dict(
        physics_device="cuda:0",
        frontend_backend="numpy",
        gpu_dynamics_enabled=True,
        physics_readback_suppressed=True,
        broadphase_type="GPU",
        cuda_device_index=0,
    )

    class Garment:
        _device = "cuda:0"

        def initialize(self):
            order.append("native_initializer")
            raise native_failure

    class Manager:
        def __init__(self):
            def step(*, render):
                assert render is False
                order.append("native_reset_sync")

            self.sim = SimpleNamespace(sim_step=step)

        def reload_envs(self, ids):
            Garment().initialize()

    def audit(payload):
        order.append("started_audit")
        append_native_audit(journal, "native_cloth_initialization", payload)

    install_cloth_initialization_sync(
        Manager,
        Garment,
        audit=audit,
        physics_settings_reader=lambda: settings,
    )
    with pytest.raises(RuntimeError) as error:
        Manager().reload_envs([0])
    assert error.value is native_failure
    assert order == ["started_audit", "native_reset_sync", "native_initializer"]
    rows = Journal.verify(journal.path)
    assert len(rows) == 1
    metadata = rows[0]["metadata"]
    assert metadata["native_phase"] == "cloth_initialization_started"
    assert metadata["physics_settings"] == settings
    assert metadata["true_particle_cloth_verified"] is False
    assert metadata["policy_control_steps_added"] == 0
    assert "real_particle_cloth" not in metadata
