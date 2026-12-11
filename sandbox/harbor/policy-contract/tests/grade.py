"""Score a candidate server using the public verifier and changing input states."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import socket
import sys

import websockets

from verify_server_contract import INTERFACE_SPECS, build_synthetic_state, verify_ws_contract


async def wait_for_server(url, proc):
    for _ in range(50):
        if proc.returncode is not None:
            raise RuntimeError(f"Candidate exited before serving (status {proc.returncode}).")
        try:
            async with websockets.connect(url, proxy=None, open_timeout=0.5):
                return
        except (OSError, TimeoutError):
            await asyncio.sleep(0.1)
    raise TimeoutError("Candidate did not listen on the requested port.")


async def verify_actions(url, interface):
    async with websockets.connect(url) as ws:
        async def request(value):
            await ws.send(json.dumps(value))
            return json.loads(await asyncio.wait_for(ws.recv(), timeout=3))

        await request({"type": "ping"})
        for change in (0.1, -0.1):
            assert (await request({"type": "reset"}))['type'] == 'reset_ack'
            for offset in (0.02, 0.04):
                state = build_synthetic_state(interface)
                state[0] += change + offset
                result = await request({"type": "obs", "state": state, "return_action_chunk": True})
                assert result["type"] == "action_chunk", f"{interface}: expected an action chunk"
                assert result["actions"] == [state] * 3, f"{interface}: expected three copies of the current state"


async def grade(server):
    for interface in INTERFACE_SPECS:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        url = f"ws://127.0.0.1:{port}"
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(server), "--port", str(port), "--interface", interface,
            cwd=server.parent,
        )
        try:
            await wait_for_server(url, proc)
            report = await verify_ws_contract(url, interface, timeout_s=3)
            assert report["chunk_length"] == 3, f"{interface}: expected three actions"
            await verify_actions(url, interface)
            print(json.dumps(report))
        finally:
            if proc.returncode is None:
                proc.kill()
            await proc.wait()


if __name__ == "__main__":
    asyncio.run(grade(Path(sys.argv[1]).resolve(strict=True)))
