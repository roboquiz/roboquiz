#!/usr/bin/env python3
"""Passively record Piper feedback through Linux SocketCAN (stdlib only).

No SDK, ROS, transmit calls, interface configuration, or actuator commands are
used. This opens additional receive sockets on already configured interfaces.
The default interfaces were verified locally as can_left and can_right.

Example (starts passive capture only when explicitly executed):
  python3 tools/songling_eval_orchestrator/capture_piper_feedback.py \
    --interfaces can_left can_right --seconds 30 --output /tmp/piper-feedback.jsonl

The JSONL contains metadata, frame records and a final summary. A second copy of
the summary is saved as OUTPUT.summary.json. Existing files are never replaced.
walltime is the userspace receive time, not a hardware/bus timestamp. Original
can_frame bytes remain in framehex; rawhex contains the declared payload bytes.
"""

from __future__ import annotations

import argparse
import json
import math
import selectors
import signal
import socket
import struct
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path


# Linux UAPI: /usr/include/linux/can.h and /usr/include/linux/can/raw.h.
CAN_EFF_FLAG = 0x80000000
CAN_RTR_FLAG = 0x40000000
CAN_ERR_FLAG = 0x20000000
CAN_EFF_MASK = 0x1FFFFFFF
CAN_RAW_FILTER = 1
CAN_RAW_ERR_FILTER = 2
SO_RXQ_OVFL = 40  # /usr/include/asm-generic/socket.h; per-socket receive drops.
CAN_FRAME = struct.Struct("=IB3x8s")  # Native canid_t, DLC, explicit pad, 8 bytes.
FEEDBACK_IDS = frozenset([0x2A1, *range(0x2A5, 0x2A9), *range(0x261, 0x267)])


def walltime(value_ns: int) -> str:
    return datetime.fromtimestamp(value_ns / 1_000_000_000, timezone.utc).isoformat(timespec="microseconds")


def decode_can_frame(data: bytes, interface: str, received_ns: int) -> dict:
    """Decode a Linux classic can_frame; never interpret partial/flagged payloads."""
    record = {"type": "frame", "walltime": walltime(received_ns),
              "walltime_ns": received_ns, "interface": interface,
              "framehex": data.hex(), "frame_length": len(data)}
    if len(data) != CAN_FRAME.size:
        record.update(can_id=None, dlc=None, rawhex="",
                      flags={"malformed_frame": True},
                      parse_error=f"expected 16-byte classic can_frame, got {len(data)}")
        return record
    raw_id, dlc, payload = CAN_FRAME.unpack(data)
    identifier = raw_id & CAN_EFF_MASK
    flags = {"extended": bool(raw_id & CAN_EFF_FLAG),
             "rtr": bool(raw_id & CAN_RTR_FLAG),
             "error": bool(raw_id & CAN_ERR_FLAG),
             "dlc_not_8": dlc != 8,
             "invalid_dlc": dlc > 8,
             "negative_gripper": False}
    record.update(can_id=f"0x{identifier:03X}", can_id_numeric=identifier,
                  can_id_raw=f"0x{raw_id:08X}", dlc=dlc, flags=flags,
                  rawhex=payload[:min(dlc, 8)].hex(), payload_storage_hex=payload.hex())
    if identifier == 0x2A8 and dlc == 8 and not (flags["extended"] or flags["rtr"] or flags["error"]):
        # Local Piper protocol: bytes 0..3 = signed big-endian, 0.001 mm units.
        # Do not clamp, zero-correct, or reuse a prior frame on any malformed input.
        gripper = int.from_bytes(payload[:4], "big", signed=True)
        record.update(gripper_raw=gripper, gripper_metres=gripper / 1_000_000,
                      gripper_status_byte=payload[6])
        flags["negative_gripper"] = gripper < 0
    return record


def selected_frame(record: dict) -> bool:
    # Error frames carry an error-class mask, not a Piper arbitration ID.
    return (record["flags"].get("error", False)
            or record["flags"].get("malformed_frame", False)
            or record.get("can_id_numeric") in FEEDBACK_IDS)


def add_to_stats(stats: dict, record: dict) -> None:
    stats["frames"] += 1
    side = stats["interfaces"].setdefault(record["interface"],
        {"frames": 0, "by_can_id": {}, "flags": {}, "gripper_samples": 0})
    side["frames"] += 1
    key = record.get("can_id") or "malformed"
    side["by_can_id"][key] = side["by_can_id"].get(key, 0) + 1
    for flag, value in record["flags"].items():
        if value:
            side["flags"][flag] = side["flags"].get(flag, 0) + 1
    if "gripper_raw" in record:
        value = record["gripper_raw"]
        side["gripper_samples"] += 1
        side["gripper_raw_min"] = min(side.get("gripper_raw_min", value), value)
        side["gripper_raw_max"] = max(side.get("gripper_raw_max", value), value)
        side["gripper_raw_last"] = value
    if "rx_queue_drops_total" in record:
        side["rx_queue_drops_total"] = record["rx_queue_drops_total"]


def feedback_filters() -> bytes:
    # Compare all identifier bits but ignore EFF/RTR flags so anomalous frames
    # using a selected ID are retained and labelled rather than silently lost.
    return b"".join(struct.pack("=II", identifier, CAN_EFF_MASK)
                    for identifier in sorted(FEEDBACK_IDS))


def capture(interfaces: list[str], seconds: float, output: Path) -> dict:
    started_ns = time.time_ns()
    started = time.monotonic()
    summary = {"type": "summary", "started_at": walltime(started_ns),
               "requested_seconds": seconds, "frames": 0, "interfaces": {},
               "passive_receive_only": True, "stop_reason": "duration_elapsed"}
    summary_path = Path(str(output) + ".summary.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        # Reserve both output files before opening any CAN sockets.
        log = stack.enter_context(output.open("x", encoding="utf-8", buffering=1))
        summary_file = stack.enter_context(summary_path.open("x", encoding="utf-8"))
        selector = stack.enter_context(selectors.DefaultSelector())
        log.write(json.dumps({"type": "metadata", "walltime": walltime(started_ns),
            "interfaces": interfaces, "requested_seconds": seconds,
            "feedback_ids": [f"0x{value:03X}" for value in sorted(FEEDBACK_IDS)],
            "include_error_frames": True, "timestamp_source": "userspace_receive",
            "passive_receive_only": True, "gripper_unit": "0.001 mm per raw integer"}) + "\n")
        try:
            for interface in interfaces:
                receiver = stack.enter_context(socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW))
                receiver.setsockopt(socket.SOL_CAN_RAW, CAN_RAW_FILTER, feedback_filters())
                receiver.setsockopt(socket.SOL_CAN_RAW, CAN_RAW_ERR_FILTER, struct.pack("=I", CAN_EFF_MASK))
                receiver.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
                receiver.setsockopt(socket.SOL_SOCKET, SO_RXQ_OVFL, 1)
                receiver.setblocking(False)
                receiver.bind((interface,))
                selector.register(receiver, selectors.EVENT_READ, interface)
                summary["interfaces"][interface] = {
                    "frames": 0, "by_can_id": {}, "flags": {}, "gripper_samples": 0,
                    "rx_queue_drops_total": 0,
                }
            deadline = time.monotonic() + seconds
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                for key, _events in selector.select(min(remaining, 0.5)):
                    try:
                        # FD reception is never enabled. Oversized/nonclassic
                        # datagrams are preserved as malformed, never decoded.
                        raw, ancillary, msg_flags, _address = key.fileobj.recvmsg(72, socket.CMSG_SPACE(4))
                    except BlockingIOError:
                        continue
                    record = decode_can_frame(raw, key.data, time.time_ns())
                    record["monotonic_ns"] = time.monotonic_ns()
                    if msg_flags & socket.MSG_TRUNC:
                        record["flags"]["socket_truncated"] = True
                    if msg_flags & socket.MSG_CTRUNC:
                        record["flags"]["ancillary_truncated"] = True
                    for level, kind, value in ancillary:
                        if level == socket.SOL_SOCKET and kind == SO_RXQ_OVFL and len(value) == 4:
                            record["rx_queue_drops_total"] = struct.unpack("=I", value)[0]
                    if selected_frame(record):
                        log.write(json.dumps(record, separators=(",", ":")) + "\n")
                        add_to_stats(summary, record)
        except KeyboardInterrupt:
            summary["stop_reason"] = "interrupted"
        except Exception as exc:
            summary.update(stop_reason="error", error=f"{type(exc).__name__}: {exc}")
        finally:
            summary.update(ended_at=walltime(time.time_ns()), elapsed_seconds=time.monotonic() - started)
            summary["frames_per_second"] = summary["frames"] / max(summary["elapsed_seconds"], 1e-9)
            log.write(json.dumps(summary, separators=(",", ":")) + "\n")
            json.dump(summary, summary_file, ensure_ascii=False, indent=2)
            summary_file.write("\n")
    return summary


def positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seconds must be a positive finite number") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("seconds must be a positive finite number")
    return seconds


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interfaces", nargs="+", default=["can_left", "can_right"])
    parser.add_argument("--seconds", type=positive_seconds, default=30.0)
    parser.add_argument("--output", type=Path, required=True, help="new JSONL evidence file; existing files are refused")
    args = parser.parse_args(argv)
    if len(set(args.interfaces)) != len(args.interfaces):
        parser.error("interfaces must not contain duplicates")
    if any(not name or len(name.encode()) > 15 or "/" in name or "\x00" in name for name in args.interfaces):
        parser.error("invalid CAN interface name")

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        result = capture(args.interfaces, args.seconds, args.output)
    except OSError as exc:
        print(f"Capture not started: {exc}", file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if result["stop_reason"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main())
