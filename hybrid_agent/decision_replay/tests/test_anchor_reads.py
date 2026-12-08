import json
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean_full.decision_replay.common import file_ref, read, write
from pyrualean_full.decision_replay.legacy.replay_anchor_reads_v1 import restore


@pytest.mark.parametrize("advance", [False, True])
def test_anchor_metadata_restores_only_without_control_advance(tmp_path, advance):
    write(tmp_path / "source.json", {})
    plan = dict(
        case_id="case",
        anchor_step=21,
        source_read_at_anchor_proven=True,
        no_later_source_controls=True,
        source_request=file_ref(tmp_path / "source.json"),
        source_events=file_ref(tmp_path / "source.json"),
        reads=[
            dict(
                method="camera_meta",
                camera="cam_right_wrist",
                metadata_binding="metaW",
                intrinsic_binding="KW",
                extrinsic_binding="EW",
                source_call_id="original",
            )
        ],
    )
    write(tmp_path / "plan.json", plan)
    state = dict(actions_executed=0, clock={"step": 21}, native_now={"task_tick": 210})
    write(tmp_path / "agent_state.json", state)
    meta = dict(intrinsic_matrix=np.eye(3).tolist(), extrinsic_matrix=np.eye(4).tolist())

    def camera_meta(camera):
        assert camera == "cam_right_wrist"
        if advance:
            (tmp_path / "agent_state.json").write_text(json.dumps(dict(state, actions_executed=1)))
        return meta

    tk = SimpleNamespace(
        env=SimpleNamespace(get_status=lambda: {"step": 21}),
        _cell_index=26,
        _globals={"robo": SimpleNamespace(camera_meta=camera_meta)},
    )
    proof = {"unresolved_bindings": ["KW", "EW", "other"]}
    if advance:
        with pytest.raises(AssertionError, match="physical state"):
            restore(tk, dict(case_id="case", anchor_step=21), tmp_path, proof, file_ref(tmp_path / "plan.json"))
        assert "KW" not in tk._globals
    else:
        result = restore(tk, dict(case_id="case", anchor_step=21), tmp_path, proof, file_ref(tmp_path / "plan.json"))
        assert result["passed"] and result["actual_controls_after"] == 0
        np.testing.assert_array_equal(tk._globals["KW"], meta["intrinsic_matrix"])
        np.testing.assert_array_equal(tk._globals["EW"], meta["extrinsic_matrix"])
        assert proof["unresolved_bindings"] == ["other"]
        assert read(tmp_path / "anchor_readonly_reconstruction.json")["native_step_after"] == 21
