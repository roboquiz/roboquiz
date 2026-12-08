"""Low-overhead wall-clock profiling for one RoboDojo evaluation run."""
from __future__ import annotations

import json
import math
import os
import statistics
import threading
import time
from contextlib import contextmanager
from pathlib import Path


class TimingRecorder:
    """Collect monotonic spans in memory and write raw events plus a summary.

    Durations from another process (the policy server) may be recorded, but
    timestamps from different processes are never subtracted from each other.
    """

    def __init__(self, output_dir, metadata=None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events_path, self.summary_path = self._output_paths()
        self.origin_ns = time.perf_counter_ns()
        self.wall_start_unix_s = time.time()
        self.metadata = dict(metadata or {})
        self.events = []
        self.lock = threading.Lock()
        self.closed = False
        self.phase = "initialization"

    def _output_paths(self):
        """Use readable names, adding a run number only on a real collision."""
        run = 1
        while True:
            infix = "" if run == 1 else f".run{run:02d}"
            events = self.output_dir / f"timing{infix}.events.jsonl"
            summary = self.output_dir / f"timing{infix}.summary.json"
            if not events.exists() and not summary.exists():
                return events, summary
            run += 1

    def set_phase(self, phase):
        self.phase = str(phase)

    def record(self, name, duration_ns, start_ns=None, **fields):
        if self.closed:
            return
        duration_ns = int(duration_ns)
        if duration_ns < 0:
            raise ValueError("duration must be non-negative")
        row = {
            "kind": "timing",
            "name": str(name),
            "phase": self.phase,
            "duration_ns": duration_ns,
            "duration_ms": duration_ns / 1e6,
            **fields,
        }
        if start_ns is not None:
            row["start_offset_ns"] = int(start_ns) - self.origin_ns
        with self.lock:
            if not self.closed:
                self.events.append(row)

    @contextmanager
    def span(self, name, **fields):
        start = time.perf_counter_ns()
        ok = False
        try:
            yield
            ok = True
        finally:
            self.record(name, time.perf_counter_ns() - start, start_ns=start,
                        status="ok" if ok else "error", **fields)

    @staticmethod
    def _percentile(values, fraction):
        if not values:
            return None
        ordered = sorted(values)
        position = (len(ordered) - 1) * fraction
        lo = math.floor(position)
        hi = math.ceil(position)
        if lo == hi:
            return ordered[lo]
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)

    def finalize(self, **metadata):
        with self.lock:
            if self.closed:
                return self.summary_path
            self.closed = True
            events = list(self.events)
        groups = {}
        for row in events:
            groups.setdefault(row["name"], []).append(row["duration_ns"])
        summary = {}
        for name, values in sorted(groups.items()):
            summary[name] = {
                "count": len(values),
                "total_s": sum(values) / 1e9,
                "mean_ms": statistics.fmean(values) / 1e6,
                "p50_ms": self._percentile(values, 0.50) / 1e6,
                "p95_ms": self._percentile(values, 0.95) / 1e6,
                "max_ms": max(values) / 1e6,
            }
        phase_groups = {}
        for row in events:
            phase_groups.setdefault(row["phase"], {}).setdefault(row["name"], []).append(row["duration_ns"])
        summary_by_phase = {}
        for phase, names in sorted(phase_groups.items()):
            summary_by_phase[phase] = {}
            for name, values in sorted(names.items()):
                summary_by_phase[phase][name] = {
                    "count": len(values),
                    "total_s": sum(values) / 1e9,
                    "mean_ms": statistics.fmean(values) / 1e6,
                    "p95_ms": self._percentile(values, 0.95) / 1e6,
                }
        header = {
            "kind": "metadata",
            "schema_version": 1,
            "clock": "time.perf_counter_ns monotonic; durations only",
            "wall_start_unix_s": self.wall_start_unix_s,
            "note": "Nested categories overlap; do not add all totals together.",
            **self.metadata,
            **metadata,
        }
        with self.events_path.open("x", encoding="utf-8") as file:
            file.write(json.dumps(header, ensure_ascii=False) + "\n")
            for row in events:
                file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        document = {
            **header,
            "wall_elapsed_s": time.time() - self.wall_start_unix_s,
            "event_count": len(events),
            "events_file": self.events_path.name,
            "summary": summary,
            "summary_by_phase": summary_by_phase,
            "interpretation": {
                "communication_connect_wall": "client websocket connect plus protocol handshake",
                "rpc_client_wall": "encode/send/wait/receive/decode; includes server work",
                "model_inference_server_wall": "server model get_action method; includes first-call compilation",
                "physics_backend_step_wall": "one simulator physics backend update",
                "scene_state_update_wall": "Isaac scene tensor/state synchronization after physics",
                "observation_camera_read_wall": "camera buffer read, excluding video finalization",
                "observation_robot_read_wall": "joint/EE/gripper observation assembly",
                "metrics_log_update_wall": "contact/state/action update and Metrics log writes",
                "metrics_subtask_detection_wall": "task reward/score state checks and subtask transition logging",
            },
        }
        self.summary_path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Metrics] timing events: {self.events_path}", flush=True)
        print(f"[Metrics] timing summary: {self.summary_path}", flush=True)
        return self.summary_path


def start(env):
    if os.environ.get("ROBODOJO_TIMING_LOGGING", "1").lower() in ("0", "false", "off"):
        return None
    output = Path(os.environ.get("ROBODOJO_TIMING_LOG_DIR", str(Path(env.save_dir) / "Metrics")))
    return TimingRecorder(output, {
        "task": env.task_name,
        "run_id": env.run_id,
        "video_finalization_included": False,
    })


@contextmanager
def optional_span(recorder, name, **fields):
    if recorder is None:
        yield
    else:
        with recorder.span(name, **fields):
            yield
