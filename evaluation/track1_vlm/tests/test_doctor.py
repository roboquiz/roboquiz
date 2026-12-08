import json

from agentbench.config import MachineConfig, ModelProfile
from agentbench.doctor import (
    check_machine,
    check_model,
    summary_lines,
    write_accepted_limit,
)
from agentbench.models import ChatClient
from fake_openai_server import FakeOpenAI

TOOL_REPLY = [
    dict(
        id="call_1",
        type="function",
        function=dict(name="report_color", arguments='{"color": "red"}'),
    )
]


def run(server, **change):
    values = dict(
        name="m",
        model="m",
        base_url=server.base_url,
        key_env="K",
        transport="json",
        max_output_tokens=131072,
        retries=0,
    )
    values.update(change)
    profile = ModelProfile(**values)
    return check_model(
        profile,
        "key",
        client_factory=lambda p: ChatClient(p, "key", sleep=lambda s: None),
    )


def test_all_model_checks_pass():
    with FakeOpenAI() as server:
        server.add_reply("OK")
        server.add_reply("Red")
        server.add_reply(None, tool_calls=TOOL_REPLY, finish="tool_calls")
        report = run(server)
        bodies = [r["body"] for r in server.requests]
    assert report["ok"] and report["accepted_max_output_tokens"] == 131072
    image = bodies[1]["messages"][0]["content"][1]
    assert image["type"] == "image_url" and image["image_url"]["url"].startswith(
        "data:image/jpeg;base64,"
    )
    assert bodies[2]["tool_choice"] == "auto"


def test_output_limit_downgrade_and_failures():
    with FakeOpenAI() as server:
        server.add_status(400, '{"error":"max_tokens exceeds the maximum of 65536"}')
        server.add_reply("OK")
        server.add_status(400, "image input not supported")
        server.add_reply("I will not call tools")
        report = run(server)
        limits = [r["body"]["max_tokens"] for r in server.requests]
    assert limits[:2] == [131072, 65536]
    assert report["accepted_max_output_tokens"] == 65536
    checks = {r["check"]: r for r in report["checks"]}
    assert checks["output_limit_rejected"]["max_output_tokens"] == 131072
    assert not checks["image"]["ok"] and checks["image"]["error"] == "http_400"
    assert not checks["tool_call"]["ok"] and not report["ok"]


def test_unrelated_400_stops_probe():
    with FakeOpenAI() as server:
        server.add_status(400, "model not found")
        report = run(server)
    assert report["accepted_max_output_tokens"] is None and not report["ok"]
    assert len(report["checks"]) == 1


def test_write_accepted_limit(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps(dict(name="m", max_output_tokens=131072)))
    assert write_accepted_limit(path, 65536)
    assert json.loads(path.read_text())["max_output_tokens"] == 65536
    assert not write_accepted_limit(path, 65536)


def test_machine_check_reports_missing_paths(tmp_path):
    (tmp_path / "native").mkdir()
    python = tmp_path / "python"
    python.write_text("")
    machine = MachineConfig(
        native_root=tmp_path / "native",
        sim_python=python,
        dataset_root=tmp_path / "absent",
        reference_root=tmp_path / "native",
        selection=tmp_path / "absent.json",
        asset_geometry=python,
        output_root=tmp_path,
    )
    report = check_machine(machine)
    failed = {r["check"] for r in report["checks"] if not r["ok"]}
    assert {"dataset_root", "selection"} <= failed
    assert "native_root" not in failed
    lines = summary_lines(dict(machine=report, models=[]))
    assert lines[0].startswith("machine: FAILED")
