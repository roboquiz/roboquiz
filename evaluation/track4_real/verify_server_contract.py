#!/usr/bin/env python3
"""Verify Track 4 real-robot WebSocket policy server JSON contracts.

Performs a strict handshake (`ping` -> `reset` -> `obs`) against either a live
WebSocket server (`--ws-url`) or in-process mock `joint14` / `eef20` servers
(`--offline`). Never commands physical hardware.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

CLIENT_ROOT = Path(__file__).resolve().with_name("client")
CAMERAS = ("head_camera", "left_wrist_camera", "right_wrist_camera")

INTERFACE_SPECS: dict[str, dict[str, Any]] = {
    "joint14": {"representation": "joint", "action_dim": 14},
    "eef20": {"representation": "eef", "action_dim": 20},
}


def _encode_dummy_rgb_png(seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    arr = rng.integers(32, 224, size=(64, 64, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_synthetic_state(interface: str) -> list[float]:
    """Return a valid finite state vector for `joint14` or `eef20`."""
    if interface == "joint14":
        state = np.zeros(14, dtype=float)
        state[6] = 0.04
        state[13] = 0.04
        return state.tolist()
    if interface == "eef20":
        # Format per arm: [xyz(3), rot6d_col0(3), rot6d_col1(3), normalized_opening(1)]
        state = np.zeros(20, dtype=float)
        for off in (0, 10):
            state[off : off + 3] = [0.25, 0.0, 0.2]
            state[off + 3 : off + 6] = [1.0, 0.0, 0.0]
            state[off + 6 : off + 9] = [0.0, 1.0, 0.0]
            state[off + 9] = 0.5
        return state.tolist()
    raise ValueError(f"Unsupported interface: {interface!r}")


def build_synthetic_obs(
    interface: str,
    pong: dict[str, Any],
    reset_ack: dict[str, Any],
    prompt: str = "Press the red button on the table.",
) -> dict[str, Any]:
    """Build a valid `obs` message compatible with the negotiated `pong` schema."""
    images = {cam: _encode_dummy_rgb_png(idx) for idx, cam in enumerate(CAMERAS)}
    payload: dict[str, Any] = {
        "type": "obs",
        "prompt": prompt,
        "state": build_synthetic_state(interface),
        "images": images,
        "return_action_chunk": True,
    }
    history_req = pong.get("observation_history")
    if isinstance(history_req, dict) and history_req.get("protocol") == "rgb_time_history_v1":
        n_frames = int(history_req.get("frames", 6))
        interval = float(history_req.get("interval_sec", 20.0 / 30.0))
        episode_id = int(reset_ack.get("episodeId", 1))
        frames: dict[str, list[dict[str, Any]]] = {}
        for cam in CAMERAS:
            cam_rows = []
            for i in range(n_frames):
                target_t = -(n_frames - 1 - i) * interval
                cam_rows.append(
                    {
                        "image": images[cam],
                        "capturedTimeSec": 0.0,
                        "targetTimeSec": target_t,
                        "firstFramePadding": i < (n_frames - 1),
                    }
                )
            frames[cam] = cam_rows
        payload["observation_history"] = {
            "protocol": "rgb_time_history_v1",
            "episodeId": episode_id,
            "clock": "client_monotonic_elapsed_seconds",
            "referenceTimeSec": 0.0,
            "intervalSec": interval,
            "firstFrameTimeSec": {cam: 0.0 for cam in CAMERAS},
            "frames": frames,
        }
    return payload


def _parse_json(raw: str) -> dict[str, Any]:
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise AssertionError(f"Expected JSON object response, got {type(obj).__name__}")
    if obj.get("type") == "error":
        raise AssertionError(f"Server returned error ({obj.get('code')}): {obj.get('message')}")
    return obj


def _validate_pong(pong: dict[str, Any], interface: str) -> None:
    expected = INTERFACE_SPECS[interface]
    if pong.get("type") != "pong":
        raise AssertionError(f"Expected type='pong', got {pong.get('type')!r}")
    if pong.get("representation") != expected["representation"]:
        raise AssertionError(
            f"Interface {interface} expects representation={expected['representation']!r}, got {pong.get('representation')!r}"
        )
    if int(pong.get("action_dim", -1)) != expected["action_dim"]:
        raise AssertionError(
            f"Interface {interface} expects action_dim={expected['action_dim']}, got {pong.get('action_dim')!r}"
        )


def _validate_action_chunk(resp: dict[str, Any], interface: str) -> tuple[int, int]:
    expected_dim = INTERFACE_SPECS[interface]["action_dim"]
    if resp.get("type") != "action_chunk":
        raise AssertionError(f"Expected type='action_chunk', got {resp.get('type')!r}")
    actions = resp.get("actions")
    arr = np.asarray(actions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != expected_dim:
        raise AssertionError(f"Expected [T, {expected_dim}] chunk with T>=1, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise AssertionError("Action chunk contains non-finite values")
    return int(arr.shape[0]), int(arr.shape[1])


async def verify_ws_contract(ws_url: str, interface: str, *, timeout_s: float = 15.0) -> dict[str, Any]:
    """Run live `ping` -> `reset` -> `obs` verification against `ws_url`."""
    import websockets

    if interface not in INTERFACE_SPECS:
        raise ValueError(f"Unsupported interface {interface!r}")

    async with websockets.connect(ws_url, max_size=32 * 1024 * 1024, ping_interval=None) as ws:
        await ws.send(json.dumps({"type": "ping"}))
        pong = _parse_json(await asyncio.wait_for(ws.recv(), timeout=timeout_s))
        _validate_pong(pong, interface)

        await ws.send(json.dumps({"type": "reset"}))
        reset_ack = _parse_json(await asyncio.wait_for(ws.recv(), timeout=timeout_s))
        if reset_ack.get("type") != "reset_ack":
            raise AssertionError(f"Expected type='reset_ack', got {reset_ack.get('type')!r}")

        obs = build_synthetic_obs(interface, pong, reset_ack)
        await ws.send(json.dumps(obs, allow_nan=False))
        action_resp = _parse_json(await asyncio.wait_for(ws.recv(), timeout=timeout_s))
        horizon, dim = _validate_action_chunk(action_resp, interface)

    return {
        "interface": interface,
        "ws_url": ws_url,
        "representation": pong.get("representation"),
        "action_dim": dim,
        "chunk_length": horizon,
        "protocol": pong.get("action_chunk_protocol"),
    }


async def run_offline_self_test() -> list[dict[str, Any]]:
    """Run in-process mock `joint14` and `eef20` WebSocket server verification."""
    import websockets

    if str(CLIENT_ROOT) not in sys.path:
        sys.path.insert(0, str(CLIENT_ROOT))
    from tools.openwam_eval_server.server import OpenWAMEEJSONServer
    from tools.pi05_eval_server.server import Pi05JSONServer

    class _MockAdapter:
        def __init__(self, rep: str, dim: int) -> None:
            self._dim = dim
            self.metadata = {"model_name": f"mock_{rep}{dim}", "representation": rep, "action_dim": dim, "action_frame": "per_arm_base"}
            self.last_prediction_metadata = {"mock": True}

        def reset(self) -> None:
            return None

        def predict(self, _payload: dict[str, Any]) -> np.ndarray:
            arr = np.zeros((10, self._dim), dtype=np.float32)
            if self._dim == 20:
                arr[:, (3, 7, 13, 17)] = 1.0
                arr[:, (9, 19)] = 0.5
            else:
                arr[:, (6, 13)] = 0.04
            return arr

    results: list[dict[str, Any]] = []
    for interface, srv_obj in (
        ("joint14", Pi05JSONServer(_MockAdapter("joint", 14))),
        ("eef20", OpenWAMEEJSONServer(_MockAdapter("eef", 20))),
    ):
        async with websockets.serve(srv_obj.handle_connection, "127.0.0.1", 0, max_size=32 * 1024 * 1024) as ws_srv:
            port = ws_srv.sockets[0].getsockname()[1]
            res = await verify_ws_contract(f"ws://127.0.0.1:{port}", interface)
            results.append(res)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ws-url", help="Live WebSocket policy server URI (e.g. ws://127.0.0.1:8850).")
    parser.add_argument("--interface", choices=sorted(INTERFACE_SPECS), help="Expected Track 4 wire interface.")
    parser.add_argument("--timeout", type=float, default=15.0, help="Per-RPC timeout in seconds.")
    parser.add_argument("--offline", action="store_true", help="Verify against in-process mock joint14 and eef20 servers.")
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    args = parser.parse_args(argv)

    if args.offline:
        if args.ws_url or args.interface:
            parser.error("--offline cannot be combined with --ws-url or --interface")
        result = {"offline": asyncio.run(run_offline_self_test())}
    else:
        if not args.ws_url or not args.interface:
            parser.error("Provide --offline OR both --ws-url and --interface")
        result = asyncio.run(verify_ws_contract(args.ws_url, args.interface, timeout_s=args.timeout))

    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")
    print(report)
    print("TRACK4_SERVER_CONTRACT_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
