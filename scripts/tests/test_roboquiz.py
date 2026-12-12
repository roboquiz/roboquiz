import json
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.roboquiz_cli.common import Workflow
from scripts.roboquiz_cli.track3 import policy_server

LAUNCHER = Path(__file__).resolve().parents[1] / "roboquiz.py"


def test_t3_default_previews_all_cases_without_writing_outputs(tmp_path):
    work = tmp_path / "output with spaces"
    result = subprocess.run([sys.executable, str(LAUNCHER), "t3", "run", "--init", str(tmp_path / "base"),
                             "--work-dir", str(work), "--dry-run"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "600/600 cases" in result.stdout
    assert result.stdout.count("[T3 · Evaluate ") == 24
    assert not work.exists()


def test_policy_server_stops_if_simulation_fails(tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    flow = Workflow(SimpleNamespace(dry_run=False))
    args = [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"]
    with pytest.raises(RuntimeError, match="simulator failed"):
        with policy_server(flow, args, {}, port, tmp_path / "server.log", timeout=10):
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                pass
            raise RuntimeError("simulator failed")
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=1)


def test_remote_t3_requires_adapter_before_starting_simulator(tmp_path):
    result = subprocess.run([sys.executable, str(LAUNCHER), "t3", "eval", "--ws-url", "ws://localhost:9999"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 2 and "requires --policy" in result.stderr
    assert "Evaluate" not in result.stdout


def test_t4_verification_writes_both_interfaces(tmp_path):
    output = tmp_path / "contract-report.json"
    result = subprocess.run([sys.executable, str(LAUNCHER), "t4", "verify", "--offline", "--output", str(output)],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(output.read_text())
    assert {r["interface"]: r["action_dim"] for r in report["offline"]} == {"joint14": 14, "eef20": 20}


def test_t3_routes_selected_cases_and_collects_reports_in_work_dir(tmp_path):
    # Use the real launcher and shell runner; replace only the simulator process.
    sim = tmp_path / "simulation-python"
    sim.write_text(f"#!{sys.executable}\n" + '''
import argparse
import json
import os
from pathlib import Path
import sys

if sys.argv[1] == "-c":
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])

from src.eval_client.result_paths import result_group

cli = argparse.ArgumentParser()
for opt in ("task_name", "env_cfg_type", "policy_name", "additional_info", "seed", "policy_server_url"):
    cli.add_argument("--" + opt, required=True)
args, _ = cli.parse_known_args()
assert args.policy_server_url == "ws://127.0.0.1:9999"
assert os.environ["ROBOQUIZ_EVAL_SPLIT"] == "id"
group = result_group("RoboDojo", args.task_name, args.policy_name, args.env_cfg_type, args.seed, args.additional_info)
result = Path(group) / os.environ["ROBODOJO_RUN_ID"] / "_result.json"
result.parent.mkdir(parents=True)
result.write_text(json.dumps({"eval_time": 5}))
''')
    sim.chmod(0o755)
    data = tmp_path / "data"
    (data / "Assets").mkdir(parents=True)
    for i in range(5):
        case = data / "eval_scenes/build_tower/id" / f"episode_{i:06d}"
        case.mkdir(parents=True)
        (case / "layout.json").write_text("{}")
    work = tmp_path / "run"
    args = [sys.executable, str(LAUNCHER), "t3", "eval", "--policy", "test_adapter",
            "--ws-url", "ws://127.0.0.1:9999", "--sim-python", str(sim), "--task", "build_tower",
            "--split", "id", "--data-root", str(data), "--work-dir", str(work)]
    result = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    reports = list((work / "evaluation").rglob("_result.json"))
    assert len(reports) == 1 and json.loads(reports[0].read_text())["eval_time"] == 5


def _t1_eval_preview(tmp_path, data):
    return subprocess.run([sys.executable, str(LAUNCHER), "t1", "eval", "--model", "example", "--data-root", str(data),
                           "--machine", str(tmp_path / "machine.json"), "--dry-run"],
                          cwd=tmp_path, capture_output=True, text=True)


def test_t1_eval_reuses_the_downloaded_case_manifests(tmp_path):
    contracts = tmp_path / "data/track1/contracts"
    (contracts / "scenes").mkdir(parents=True)
    for split in ("id", "ood", "rec"):
        (contracts / "scenes" / f"unibench-{split}24-v1.json").write_text("{}")
        (contracts / f"{split}24.asset-geometry.v1.json").write_text("{}")
    result = _t1_eval_preview(tmp_path, tmp_path / "data")
    assert result.returncode == 0, result.stderr
    assert "Build case manifests" not in result.stdout
    assert "Roll out, probe, and score" in result.stdout


def test_t1_eval_builds_missing_manifests_and_refuses_a_partial_set(tmp_path):
    contracts = tmp_path / "data/track1/contracts"
    contracts.mkdir(parents=True)
    result = _t1_eval_preview(tmp_path, tmp_path / "data")
    assert result.returncode == 0, result.stderr
    assert "Build case manifests" in result.stdout
    (contracts / "scenes").mkdir()
    (contracts / "scenes/unibench-id24-v1.json").write_text("{}")
    result = _t1_eval_preview(tmp_path, tmp_path / "data")
    assert result.returncode != 0 and "Incomplete Track 1 case manifests" in result.stderr
