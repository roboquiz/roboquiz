#!/usr/bin/env bash
set -eu
cd "${ROBOQUIZ_TASK_WORKDIR:-/app}"
cat > server.py <<'PY'
import argparse
import asyncio
import json

import websockets


async def run(port, interface):
    representation, dim = {"joint14": ("joint", 14), "eef20": ("eef", 20)}[interface]

    async def handle(ws):
        async for message in ws:
            req = json.loads(message)
            kind = req.get("type")
            if kind == "ping":
                reply = {"type": "pong", "representation": representation, "action_dim": dim}
            elif kind == "reset":
                reply = {"type": "reset_ack"}
            elif kind == "obs" and len(req.get("state", [])) == dim:
                reply = {"type": "action_chunk", "actions": [req["state"]] * 3}
            else:
                reply = {"type": "error", "message": "unsupported request"}
            await ws.send(json.dumps(reply, allow_nan=False))

    async with websockets.serve(handle, "127.0.0.1", port):
        await asyncio.Future()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--interface", choices=("joint14", "eef20"), required=True)
    args = cli.parse_args()
    asyncio.run(run(args.port, args.interface))
PY
