from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys

import pytest

TRACK4_DIR = Path(__file__).resolve().parents[1]
if str(TRACK4_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK4_DIR))

import verify_server_contract as vsc  # noqa: E402


def test_offline_cli_passes() -> None:
    proc = subprocess.run(
        [sys.executable, str(TRACK4_DIR / "verify_server_contract.py"), "--offline"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "TRACK4_SERVER_CONTRACT_PASS" in proc.stdout


def test_history_and_mismatch_validation() -> None:
    import websockets

    seen_histories: list[str] = []

    async def handler(ws):
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "ping":
                await ws.send(
                    json.dumps(
                        {
                            "type": "pong",
                            "representation": "eef",
                            "action_dim": 20,
                            "action_chunk_protocol": "eef20_chunk_v1",
                            "observation_history": {
                                "protocol": "rgb_time_history_v1",
                                "frames": 6,
                                "interval_sec": 20.0 / 30.0,
                            },
                        }
                    )
                )
            elif mtype == "reset":
                await ws.send(json.dumps({"type": "reset_ack", "episodeId": 7}))
            else:
                hist = msg.get("observation_history", {})
                seen_histories.append(str(hist.get("protocol")))
                assert hist.get("episodeId") == 7
                assert len(hist["frames"]["head_camera"]) == 6
                await ws.send(
                    json.dumps(
                        {
                            "type": "action_chunk",
                            "actions": [[0.0] * 20 for _ in range(4)],
                        }
                    )
                )

    async def exercise():
        async with websockets.serve(handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            url = f"ws://127.0.0.1:{port}"
            res = await vsc.verify_ws_contract(url, "eef20")
            assert res["chunk_length"] == 4
            assert res["action_dim"] == 20
            with pytest.raises(AssertionError, match="representation"):
                await vsc.verify_ws_contract(url, "joint14")

    asyncio.run(exercise())
    assert seen_histories == ["rgb_time_history_v1"]
