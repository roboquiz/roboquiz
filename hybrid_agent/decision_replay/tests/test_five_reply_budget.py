import json
import sys
from types import SimpleNamespace

from pyrualean_full.decision_replay.common import file_ref, read, write
from pyrualean_full.decision_replay.legacy import replay_closed_loop_v1 as loop, replay_continuation_v1 as old


def test_empty_and_nudged_replies_stop_at_five(tmp_path, monkeypatch):
    class Transcript:
        def __init__(self, path):
            self.recorded = []

        def add(self, message, images=None):
            self.recorded.append(message)

    monkeypatch.setitem(
        sys.modules,
        "pyrualean.openai_runtime",
        SimpleNamespace(
            IMAGE_NOTE="{sources}",
            NUDGE_TEXT="native nudge",
            _resize_png=lambda x, side: (x, None),
            _tool_result_text=lambda x: json.dumps(x.result),
            _parse_arguments=lambda raw: (json.loads(raw), None),
            _Transcript=Transcript,
        ),
    )
    monkeypatch.setitem(sys.modules, "replay_continuation_v1", old)
    protocol = dict(
        execution_protocol="local_closed_loop_v2_five_replies",
        source_python_cells=20,
        effective_absolute_python_cell_ceiling=100,
        real_control_budget=250,
        response_round_budget=5,
        wall_time_budget_s=30,
        remaining_native_nudges=20,
    )
    write(tmp_path / "protocol.json", protocol)
    write(tmp_path / "agent_state.json", dict(actions_executed=0, local_target_achieved=False, native_now={}))
    write(tmp_path / "empty_reply.json", dict(status=200, response={"choices": [{"message": {"content": ""}}]}))
    toolkit = SimpleNamespace(
        finish=None,
        turn_budget_exhausted=False,
        _globals={},
        _cell_index=20,
        max_turns=100,
        calls_used=1,
        windows_used=2,
    )
    served = []

    def reply(_):
        boxes = [p for p in (tmp_path / "continuation").glob("round_*") if not (p / "inbox.json").exists()]
        assert len(boxes) == 1
        box = boxes[0]
        out = read(box / "outbox.json")
        served.append(out["next_round"])
        assert out["messages"][-1] == {"role": "user", "content": "native nudge"}
        write(box / "inbox.json", dict(response=file_ref(tmp_path / "empty_reply.json")))

    monkeypatch.setattr(loop.time, "sleep", reply)
    tools, reason, rounds = loop.execute_rounds(
        toolkit,
        dict(source_cells=20, unresolved_bindings=[]),
        tmp_path / "empty_reply.json",
        tmp_path,
        0,
        tmp_path / "protocol.json",
    )
    assert (tools, reason, rounds) == ([], "round_budget_exhausted", 5)
    assert served == [2, 3, 4, 5]
    assert not (tmp_path / "continuation/round_06").exists()
    assert read(tmp_path / "continuation_record.json")["remaining_native_nudges"] == 16
