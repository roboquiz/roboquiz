"""Exercise the real launcher with frozen-native/package-layout CPU fixtures."""
from pathlib import Path
import json
import os
import shlex
import subprocess
import sys

import pytest

ROOT = Path(__file__).parents[1]


def run_import(tmp_path, *, retain_runtime_root=True, missing_dependency=False,
               native_regular=False, native_utils_regular=False, bridge=False,
               changed_source=False, foreign_cached=False):
    runtime, native, project = (tmp_path / name for name in ("runtime", "native", "project"))
    transport = runtime / "XPolicyLab/utils/client_server/ws"
    transport.mkdir(parents=True)
    # The installed complete package has __init__.py; the frozen tree has only
    # an incomplete namespace. This matches arrange ID1's actual failure.
    (runtime / "XPolicyLab/__init__.py").write_text("")
    (native / "XPolicyLab/utils").mkdir(parents=True)
    if native_regular:
        (native / "XPolicyLab/__init__.py").write_text("")
    if native_utils_regular:
        (native / "XPolicyLab/utils/__init__.py").write_text("")
    (native / "XPolicyLab/native_only.py").write_text("SOURCE = 'native'\n")
    (runtime / "XPolicyLab/native_only.py").write_text("SOURCE = 'wrong-fallback'\n")
    (transport.parent / "__init__.py").write_text("")
    (transport / "__init__.py").write_text(
        "from XPolicyLab.utils.client_server.ws.model_client import WsModelClient\n")
    (transport / "model_client.py").write_text(
        ("import genuinely_missing_transport_dependency\n" if missing_dependency else "")
        + "class WsModelClient:\n"
        + "    def __init__(self, **kwargs):\n"
        + "        raise AssertionError('Import must not create a model connection')\n")
    # Native eval_env's first import is exactly this form; no SDK or provider
    # is needed to reproduce the missing absolute package root.
    (native / "eval_import.py").write_text(
        "from client_server.ws.model_client import WsModelClient\n")
    (runtime / "scripts").mkdir()
    (runtime / "env.sh").write_text('export PYTHONPATH="$AB_RUNTIME_ROOT"\n')
    (runtime / "scripts/sim_env.sh").write_text('export ROBODOJO_KIT_ARGS=""\n')
    launch = (ROOT / "scripts/sim_runtime.sh").read_text()
    if not retain_runtime_root:
        launch = launch.replace("$AB_NATIVE_ROOT:$AB_RUNTIME_ROOT:$AB_RUNTIME_ROOT/XPolicyLab/utils",
                                "$AB_NATIVE_ROOT:$AB_RUNTIME_ROOT/XPolicyLab/utils")
    script = tmp_path / "launch.sh"; script.write_text(launch)
    probe = tmp_path / "probe.py"
    setup = ""
    if bridge:
        setup = (
            f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r})\n"
            "from pathlib import Path\n"
            "import agentbench.runtime.id24_transport as bridge\n"
            "from agentbench.storage import file_sha\n"
            f"transport = Path({str(transport.parent)!r})\n"
            "bridge.TRANSPORT_SOURCES = {str(p.relative_to(transport)):file_sha(p) for p in transport.rglob('*.py')}\n"
            + ("(transport / '__init__.py').write_text('# changed after binding\\n')\n" if changed_source else "")
            + ("from types import ModuleType\n"
               "foreign = transport.parents[2] / 'foreign.py'; foreign.write_text('')\n"
               "cached = ModuleType('client_server.ws.model_client'); cached.__file__ = str(foreign)\n"
               "sys.modules[cached.__name__] = cached\n" if foreign_cached else "")
            + f"receipt = bridge.install_transport_package_bridge({str(native)!r}, os.environ['AB_EVALUATOR_RUNTIME_ROOT'])\n"
            + ("from XPolicyLab.native_only import SOURCE; assert SOURCE == 'native'\n" if native_regular else "")
            + f"assert receipt['fallback_applied'] is {native_regular!r}\n"
            "assert receipt['model_clients_constructed'] == 0\n"
        )
    probe.write_text(
        "import json, os, socket\n"
        "def forbidden(*a, **k): raise AssertionError('No network permitted')\n"
        "socket.create_connection = forbidden\n"
        "socket.socket.connect = forbidden\n"
        + setup +
        "import eval_import\n"
        "from XPolicyLab.utils.client_server.ws.model_client import WsModelClient\n"
        "print(json.dumps({'name': eval_import.WsModelClient.__name__, 'package_module': WsModelClient.__module__,"
        " 'gpu': os.environ['CUDA_VISIBLE_DEVICES']}))\n")
    environment = {"PATH": os.environ["PATH"], "AB_EPISODE_ROOT": str(tmp_path / "episode"),
                   "E2RUA_RUNTIME_ROOT": str(runtime)}
    result = subprocess.run(["bash", str(script), str(project), str(native), sys.executable, "3", str(probe)],
                            env=environment, text=True, capture_output=True, timeout=30)
    return result


def test_launcher_restores_both_transport_package_roots_without_connecting(tmp_path):
    result = run_import(tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"name": "WsModelClient", "gpu": "3",
                                         "package_module": "XPolicyLab.utils.client_server.ws.model_client"}


def test_previous_launcher_path_reproduces_frozen_runtime_failure(tmp_path):
    result = run_import(tmp_path, retain_runtime_root=False)
    assert result.returncode != 0
    assert "No module named 'XPolicyLab.utils" in result.stderr


def test_real_transport_dependency_errors_are_not_replaced_with_a_shim(tmp_path):
    result = run_import(tmp_path, missing_dependency=True)
    assert result.returncode != 0
    assert "No module named 'genuinely_missing_transport_dependency'" in result.stderr


def test_regular_native_package_reproduces_cover_failure_despite_runtime_root(tmp_path):
    result = run_import(tmp_path, native_regular=True)
    assert result.returncode != 0
    assert "No module named 'XPolicyLab.utils.client_server'" in result.stderr


@pytest.mark.parametrize("regular,utils_regular", [(False, False), (True, False), (True, True)])
def test_id24_bridge_supplies_only_missing_transport_preserving_native_modules(tmp_path, regular, utils_regular):
    result = run_import(tmp_path, native_regular=regular, native_utils_regular=utils_regular, bridge=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["name"] == "WsModelClient"


def test_id24_bridge_retains_real_dependency_failures(tmp_path):
    result = run_import(tmp_path, native_regular=True, bridge=True, missing_dependency=True)
    assert result.returncode != 0
    assert "No module named 'genuinely_missing_transport_dependency'" in result.stderr


def test_id24_bridge_rejects_source_changes(tmp_path):
    result = run_import(tmp_path, native_regular=True, bridge=True, changed_source=True)
    assert result.returncode != 0
    assert "id24_transport_source_changed" in result.stderr


def test_id24_bridge_rejects_conflicting_already_loaded_transport(tmp_path):
    result = run_import(tmp_path, native_regular=True, bridge=True, foreign_cached=True)
    assert result.returncode != 0
    assert "id24_transport_model_client_origin_unexpected" in result.stderr


def test_native_policy_guard_does_not_create_provider_or_network(monkeypatch):
    import socket
    from agentbench.runtime.server import NoAutonomousPolicy
    def forbidden(*args, **kwargs):
        pytest.fail("No websocket/network connection is permitted")
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    policy = NoAutonomousPolicy(url="ws://not-used", evaluation_id="unused")
    assert policy.call("reset") is None
    with pytest.raises(RuntimeError, match="autonomous policy loop is disabled"):
        policy.call("get_action")
    policy.close()
