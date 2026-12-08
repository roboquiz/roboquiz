"""Verify the closed native video without changing native task scores."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

from .storage import file_sha, read_json, write_new


class RecordingInvalid(RuntimeError):
    category = "video_recording_invalid"


def _fail(reason):
    raise RecordingInvalid(reason)


def _positive(value, reason):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        _fail(reason)
    return float(value)


def verify_native_recording(root, *, runner=subprocess.run, ffprobe="ffprobe") -> dict:
    """Count decoded frames after scene.close and publish immutable evidence.

    The initial frame is included: video_frames == native_control_steps + 1.
    The video's encoded duration is frame_count / FPS, one frame longer than
    the interval between first and final native observation timestamps.
    """
    root = Path(root)
    summary_path, reset_path, outcome_path = (
        root / "sim/summary.json",
        root / "sim/reset.json",
        root / "sim/evaluation_outcome.json",
    )
    video = root / "sim/sensors.mp4"
    try:
        summary, reset, outcome = (
            read_json(summary_path),
            read_json(reset_path),
            read_json(outcome_path),
        )
    except (OSError, ValueError, TypeError):
        _fail("native_recording_metadata_missing_or_invalid")
    if not all(isinstance(row, dict) for row in (summary, reset, outcome)):
        _fail("native_recording_metadata_missing_or_invalid")
    episode_id = summary.get("episode_id")
    steps, frames = summary.get("step_id"), summary.get("video_frames")
    if (
        not isinstance(episode_id, str)
        or not episode_id
        or reset.get("episode_id") != episode_id
    ):
        _fail("native_recording_episode_identity_mismatch")
    if (
        type(steps) is not int
        or steps < 0
        or type(frames) is not int
        or frames != steps + 1
    ):
        _fail("native_recording_summary_frame_count_mismatch")
    if (
        outcome.get("native_control_steps") != steps
        or type(outcome.get("native_control_steps")) is not int
    ):
        _fail("native_recording_execution_step_count_mismatch")
    dt = _positive(summary.get("control_dt"), "native_recording_control_dt_invalid")
    expected_fps = 1.0 / dt
    if not 0.1 <= expected_fps <= 1000:
        _fail("native_recording_fps_out_of_range")
    if not video.is_file() or video.is_symlink() or video.stat().st_size == 0:
        _fail("native_recording_video_missing_or_empty")
    command = [
        str(ffprobe),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,duration:format=duration",
        "-of",
        "json",
        str(video),
    ]
    try:
        probe = runner(
            command, capture_output=True, text=True, check=False, timeout=120
        )
    except (OSError, subprocess.TimeoutExpired):
        _fail("native_recording_probe_unavailable")
    if probe.returncode != 0 or (probe.stderr or "").strip():
        _fail("native_recording_decode_failed")
    try:
        result = json.loads(probe.stdout)
        streams = result["streams"]
        if not isinstance(streams, list) or len(streams) != 1:
            _fail("native_recording_video_stream_missing_or_ambiguous")
        stream = streams[0]
        count_value = stream["nb_read_frames"]
        if isinstance(count_value, bool) or not re.fullmatch(
            r"[0-9]+", str(count_value)
        ):
            _fail("native_recording_decoded_frame_count_invalid")
        count = int(count_value)
        fps = float(Fraction(stream.get("avg_frame_rate") or stream["r_frame_rate"]))
        duration = float(stream.get("duration") or result["format"]["duration"])
        width, height = stream["width"], stream["height"]
        codec = stream["codec_name"]
    except RecordingInvalid:
        raise
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        _fail("native_recording_probe_metadata_invalid")
    if count != frames:
        _fail("native_recording_decoded_frame_count_mismatch")
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        _fail("native_recording_dimensions_invalid")
    if not isinstance(codec, str) or not re.fullmatch(r"[A-Za-z0-9_]+", codec):
        _fail("native_recording_codec_invalid")
    fps = _positive(fps, "native_recording_decoded_fps_invalid")
    duration = _positive(duration, "native_recording_duration_invalid")
    if not math.isclose(fps, expected_fps, rel_tol=0.001, abs_tol=0.001):
        _fail("native_recording_fps_mismatch")
    expected_duration = count / fps
    if abs(duration - expected_duration) > max(0.01, dt * 1.1):
        _fail("native_recording_duration_mismatch")
    receipt = dict(
        schema="agentbench.native-recording-verification.v1",
        verified=True,
        episode_id=episode_id,
        native_control_steps=steps,
        video_frames=count,
        control_dt=dt,
        fps=fps,
        duration_seconds=duration,
        expected_duration_seconds=expected_duration,
        initial_frame_included=True,
        native_task_score_modified=False,
        video=dict(
            path="sim/sensors.mp4",
            sha256=file_sha(video),
            bytes=video.stat().st_size,
            width=width,
            height=height,
            codec=codec,
        ),
        source_sha256=dict(
            summary=file_sha(summary_path),
            reset=file_sha(reset_path),
            native_outcome=file_sha(outcome_path),
        ),
        probe=dict(
            command=command,
            returncode=probe.returncode,
            decoded_count=True,
            stdout_sha256=hashlib.sha256(probe.stdout.encode()).hexdigest(),
            stderr_sha256=hashlib.sha256((probe.stderr or "").encode()).hexdigest(),
            timeout_seconds=120,
        ),
    )
    write_new(root / "recording_verification.json", receipt)
    return receipt
