import json
import sys
from types import SimpleNamespace

import pytest

from pyrualean_full.decision_replay.campaign_continuation import prepare_followup
from pyrualean_full.decision_replay.common import file_ref, read, write
from pyrualean_full.decision_replay.legacy import replay_closed_loop_v1 as loop, replay_continuation_v1 as old


@pytest.mark.parametrize(
    "protocol_name,budget", [("local_closed_loop_v1", 8), ("local_closed_loop_v2_five_replies", 5)]
)
def test_first_motion_feedback_reaches_second_motion(tmp_path, monkeypatch, protocol_name, budget):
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
        execution_protocol=protocol_name,
        source_python_cells=5,
        effective_absolute_python_cell_ceiling=13,
        real_control_budget=250,
        response_round_budget=budget,
        wall_time_budget_s=30,
        remaining_native_nudges=2,
    )
    write(tmp_path / "protocol.json", protocol)
    initial = dict(actions_executed=0, local_target_achieved=False, native_now={})
    write(tmp_path / "agent_state.json", initial)
    for number in (1, 2):
        write(
            tmp_path / f"response{number}.json",
            dict(
                status=200,
                response={
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": f"call{number}",
                                        "function": {
                                            "name": "python",
                                            "arguments": json.dumps({"code": f"move{number}()"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            ),
        )

    class Toolkit:
        finish = None
        turn_budget_exhausted = False
        _globals = {}
        _cell_index = 5
        max_turns = 13
        calls_used = 1
        windows_used = 1

        def execute_tool(self, name, args):
            self._cell_index += 1
            count = self._cell_index - 5
            state = dict(initial, actions_executed=3 * count, local_target_achieved=count == 2)
            (tmp_path / "agent_state.json").write_text(json.dumps(state))
            return SimpleNamespace(result={"feedback": f"real motion {count}"}, images=[])

    def reply(_):
        mailbox = tmp_path / "continuation/round_02"
        outbox = read(mailbox / "outbox.json")
        assert outbox["actions_executed"] == 3
        assert "real motion 1" in outbox["messages"][1]["content"]
        assert read(outbox["state_after_round"]["path"])["actions_executed"] == 3
        write(mailbox / "inbox.json", {"response": file_ref(tmp_path / "response2.json")})

    monkeypatch.setattr(loop.time, "sleep", reply)
    records, stop, rounds = loop.execute_rounds(
        Toolkit(),
        {"source_cells": 5, "unresolved_bindings": []},
        tmp_path / "response1.json",
        tmp_path,
        0,
        tmp_path / "protocol.json",
    )
    assert (stop, rounds) == ("local_goal_achieved", 2)
    assert len(records) == 2
    final = read(tmp_path / "continuation_record.json")
    assert [r["real_controls_after"] for r in final["round_states"]] == [3, 6]
    assert final["forced_scoring_tail_controls"] == 0


@pytest.mark.parametrize(
    "state,finish,budget,reason",
    [
        ({"actions_executed": 1, "local_target_achieved": False}, None, False, None),
        ({"actions_executed": 250}, None, False, "control_budget_exhausted"),
        ({"actions_executed": 3, "local_target_achieved": True}, None, False, "local_goal_achieved"),
        ({"actions_executed": 3}, {"success": False}, False, "model_finish"),
        ({"actions_executed": 0}, None, True, "python_cell_budget_exhausted"),
    ],
)
def test_motion_alone_does_not_terminate(state, finish, budget, reason):
    toolkit = SimpleNamespace(finish=finish, turn_budget_exhausted=budget)
    assert loop.terminal_reason(state, toolkit, {"real_control_budget": 250}) == reason


def test_followup_binds_nonzero_physics_and_preserves_prefix(tmp_path):
    stage = tmp_path
    execution = stage / "execution"
    mailbox = execution / "continuation/round_05"
    protocol = dict(execution_protocol="local_closed_loop_v1", real_control_budget=250, response_round_budget=8)
    write(stage / "local_closed_loop_protocol.json", protocol)
    original = {"messages": [{"role": "user", "content": "same frozen condition"}], "model": "deepseek-flash"}
    write(stage / "request/prepared_request.json", original)
    write(execution / "real_state.json", {"actions_executed": 19})
    response = {"role": "assistant", "content": "", "tool_calls": []}
    write(stage / "response.json", {"status": 200, "response": {"choices": [{"message": response}]}})
    write(
        mailbox / "outbox.json",
        dict(
            execution_protocol="local_closed_loop_v1",
            next_round=5,
            persistent_native_toolkit=True,
            actions_executed=19,
            responses=[file_ref(stage / "response.json")],
            messages=[response, {"role": "tool", "content": "actual state after 19 controls"}],
            protocol=file_ref(stage / "local_closed_loop_protocol.json"),
            state_after_round=file_ref(execution / "real_state.json"),
        ),
    )
    prepare_followup(stage, mailbox)
    body = read(mailbox / "request/prepared_request.json")
    assert body["messages"][:1] == original["messages"]
    assert body["messages"][-1]["content"] == "actual state after 19 controls"
