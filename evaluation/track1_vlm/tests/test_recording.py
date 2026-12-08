import json
import subprocess
from types import SimpleNamespace

import pytest

from agentbench.recording import RecordingInvalid, verify_native_recording
from agentbench.storage import file_sha, read_json, write_new


def recording(tmp_path, *, steps=5):
    write_new(
        tmp_path / "sim/summary.json",
        dict(
            episode_id="physical-104",
            step_id=steps,
            video_frames=steps + 1,
            control_dt=0.04,
        ),
    )
    write_new(tmp_path / "sim/reset.json", dict(episode_id="physical-104", step_id=0))
    write_new(
        tmp_path / "sim/evaluation_outcome.json",
        dict(native_control_steps=steps, native_success=True, native_score=1.0),
    )
    (tmp_path / "sim/sensors.mp4").write_bytes(b"encoded video fixture")
    return dict(
        streams=[
            dict(
                codec_name="h264",
                width=1920,
                height=360,
                avg_frame_rate="25/1",
                r_frame_rate="25/1",
                nb_read_frames=str(steps + 1),
                duration=str((steps + 1) * 0.04),
            )
        ],
        format={"duration": str((steps + 1) * 0.04)},
    )


def probe(value, **overrides):
    def run(command, **kwargs):
        assert "-count_frames" in command and "-select_streams" in command
        assert kwargs == dict(capture_output=True, text=True, check=False, timeout=120)
        return SimpleNamespace(
            returncode=overrides.get("returncode", 0),
            stdout=overrides.get("stdout", json.dumps(value)),
            stderr=overrides.get("stderr", ""),
        )

    return run


def replace_json(path, value):
    path.unlink()
    write_new(path, value)


def test_closed_video_is_decoded_counted_and_bound_without_changing_task_score(
    tmp_path,
):
    value = recording(tmp_path)
    before = (tmp_path / "sim/evaluation_outcome.json").read_bytes()
    receipt = verify_native_recording(tmp_path, runner=probe(value))
    assert receipt["verified"] and receipt["video_frames"] == 6
    assert (
        receipt["native_control_steps"] == 5 and receipt["episode_id"] == "physical-104"
    )
    assert receipt["video"]["sha256"] == file_sha(tmp_path / "sim/sensors.mp4")
    assert receipt["native_task_score_modified"] is False
    assert (tmp_path / "sim/evaluation_outcome.json").read_bytes() == before
    assert read_json(tmp_path / "recording_verification.json") == receipt
    assert "untrusted decoder message" not in json.dumps(receipt)


def test_initialization_only_video_has_one_initial_frame(tmp_path):
    value = recording(tmp_path, steps=0)
    receipt = verify_native_recording(tmp_path, runner=probe(value))
    assert receipt["video_frames"] == 1 and receipt["native_control_steps"] == 0


@pytest.mark.parametrize("kind", ["missing", "empty"])
def test_missing_or_empty_video_never_qualifies(kind, tmp_path):
    value = recording(tmp_path)
    video = tmp_path / "sim/sensors.mp4"
    video.unlink()
    if kind == "empty":
        video.touch()
    with pytest.raises(RecordingInvalid, match="missing_or_empty"):
        verify_native_recording(tmp_path, runner=probe(value))
    assert not (tmp_path / "recording_verification.json").exists()


@pytest.mark.parametrize(
    "field,wrong",
    [
        ("nb_read_frames", "5"),
        ("nb_read_frames", "N/A"),
        ("avg_frame_rate", "30/1"),
        ("avg_frame_rate", "0/0"),
        ("duration", "5.0"),
        ("width", 0),
        ("height", True),
    ],
)
def test_invalid_decode_count_timing_or_dimensions_fail_closed(field, wrong, tmp_path):
    value = recording(tmp_path)
    value["streams"][0][field] = wrong
    with pytest.raises(RecordingInvalid) as error:
        verify_native_recording(tmp_path, runner=probe(value))
    assert error.value.category == "video_recording_invalid"
    assert not (tmp_path / "recording_verification.json").exists()


@pytest.mark.parametrize(
    "path,changes",
    [
        ("summary.json", {"video_frames": 5}),
        ("summary.json", {"step_id": True}),
        ("summary.json", {"control_dt": -0.04}),
        ("reset.json", {"episode_id": "other-episode"}),
        ("evaluation_outcome.json", {"native_control_steps": 4}),
    ],
)
def test_native_identity_steps_and_frame_budget_cannot_be_mixed(
    path, changes, tmp_path
):
    value = recording(tmp_path)
    target = tmp_path / "sim" / path
    data = read_json(target)
    data.update(changes)
    replace_json(target, data)
    with pytest.raises(RecordingInvalid):
        verify_native_recording(tmp_path, runner=probe(value))


@pytest.mark.parametrize(
    "failure", ["exit", "invalid_json", "timeout", "missing_tool", "decoder_error"]
)
def test_decoder_infrastructure_fault_does_not_become_a_native_task_zero(
    failure, tmp_path
):
    value = recording(tmp_path)
    before = (tmp_path / "sim/evaluation_outcome.json").read_bytes()
    if failure == "exit":
        runner = probe(value, returncode=1)
    elif failure == "invalid_json":
        runner = probe(value, stdout="decoder garbage")
    elif failure == "decoder_error":
        runner = probe(
            value, stderr="untrusted decoder failure while concealing pixels"
        )
    else:

        def runner(command, **kwargs):
            if failure == "timeout":
                raise subprocess.TimeoutExpired(command, kwargs["timeout"])
            raise FileNotFoundError("missing ffprobe fixture")

    with pytest.raises(RecordingInvalid):
        verify_native_recording(tmp_path, runner=runner)
    assert (tmp_path / "sim/evaluation_outcome.json").read_bytes() == before


def test_probe_format_duration_can_supply_missing_stream_duration(tmp_path):
    value = recording(tmp_path)
    value["streams"][0].pop("duration")
    assert (
        verify_native_recording(tmp_path, runner=probe(value))["duration_seconds"]
        == 0.24
    )


def test_nonobject_summary_is_recording_fault_not_uncategorized_exception(tmp_path):
    value = recording(tmp_path)
    replace_json(tmp_path / "sim/summary.json", [])
    with pytest.raises(RecordingInvalid, match="metadata_missing_or_invalid"):
        verify_native_recording(tmp_path, runner=probe(value))
